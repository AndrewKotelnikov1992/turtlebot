"""One TF publisher, one command path. Start with SLAM until a map is saved."""

import json
import os
from pathlib import Path

import xacro
from ament_index_python.packages import get_package_share_directory as share
from launch import LaunchDescription
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode
from robot_bringup.floor import atomic
from robot_bringup.lattice import primitives


def generate_launch_description():
    config = Path(share("robot_bringup")) / "config"
    lidar = Path(share("ldlidar_node")) / "params"
    data = Path(os.environ.get("TB_DATA", "/data"))
    data.mkdir(parents=True, exist_ok=True)
    lattice = data / "diff-4cm.json"
    atomic(lattice, json.dumps(primitives()).encode())
    saved = data / "home.yaml"
    params = str(config / "nav.yaml")
    urdf = xacro.process_file(str(config / "turtlebot.urdf.xacro")).toxml()

    def manager(name, nodes):
        return Node(
            package="nav2_lifecycle_manager",
            executable="lifecycle_manager",
            name=name,
            parameters=[{"autostart": True, "node_names": nodes, "bond_timeout": 8.0}],
        )

    nodes = [
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            parameters=[{"robot_description": urdf}],
        ),
        ComposableNodeContainer(
            name="ldlidar_container",
            namespace="",
            package="rclcpp_components",
            executable="component_container_isolated",
            composable_node_descriptions=[
                ComposableNode(
                    package="ldlidar_component",
                    plugin="ldlidar::LdLidarComponent",
                    name="ldlidar_node",
                    parameters=[str(lidar / "ldlidar.yaml")],
                )
            ],
        ),
        manager("lidar_lifecycle", ["ldlidar_node"]),
        Node(
            package="robot_driver", executable="robot_driver_node", name="robot_driver"
        ),
        Node(
            package="robot_bringup",
            executable="home",
            name="home",
            parameters=[{"mapping": not saved.exists()}],
            output="screen",
        ),
    ]
    if os.environ.get("TB_SIMULATION") == "1":
        if os.environ.get("ROS_DOMAIN_ID") != "97" or Path("/dev/ttyTHS2").exists():
            raise RuntimeError("Simulation needs isolated hardware and domain")
        nodes = [nodes[0], nodes[-1]]
    nodes.append(Node(package="robot_bringup", executable="local_odometry", output="screen"))
    if saved.exists():
        nodes += [
            Node(
                package="nav2_map_server",
                executable="map_server",
                name="map_server",
                parameters=[{"yaml_filename": str(saved)}],
            ),
            Node(
                package="nav2_amcl", executable="amcl", name="amcl", parameters=[params]
            ),
            manager("localization_lifecycle", ["map_server", "amcl"]),
        ]
    else:
        slam = (
            Path(share("slam_toolbox")) / "config" / "mapper_params_online_async.yaml"
        )
        nodes.append(
            Node(
                package="slam_toolbox",
                executable="async_slam_toolbox_node",
                name="slam_toolbox",
                output="screen",
                parameters=[
                    str(slam),
                    {
                        "scan_topic": "/mapping/scan",
                        # Humble filters by XY travel before checking heading.
                        # The LD19 sits 33.1 mm behind the axle, so a pivot
                        # of ~5 degrees moves this frame by ~3 mm.
                        "base_frame": "ldlidar_base",
                        "resolution": 0.04,
                        "minimum_time_interval": 0.15,
                        "minimum_travel_distance": 0.003,
                        # Repeated corridor walls gave a spurious 1.4 m loop
                        # correction. Keep local matching but limit loop search
                        # to nearby revisits with stronger endpoint support.
                        "loop_search_maximum_distance": 1.0,
                        "loop_search_space_dimension": 1.2,
                        "loop_match_minimum_response_coarse": 0.50,
                        "loop_match_minimum_response_fine": 0.60,
                        "loop_match_minimum_chain_size": 15,
                        "scan_queue_size": 3,
                        "minimum_travel_heading": 0.10,
                        "map_update_interval": 1.0,
                        "transform_publish_period": 0.05,
                        "max_laser_range": 10.0,
                        "min_laser_range": 0.03,
                        "min_pass_through": 0,
                    },
                ],
            )
        )
    nodes += [
        Node(
            package="nav2_controller",
            executable="controller_server",
            name="controller_server",
            parameters=[params],
            remappings=[("cmd_vel", "/drive/nav")],
        ),
        Node(
            package="nav2_planner",
            executable="planner_server",
            name="planner_server",
            parameters=[params, {"GridBased.lattice_filepath": str(lattice)}],
        ),
        Node(
            package="nav2_bt_navigator",
            executable="bt_navigator",
            name="bt_navigator",
            parameters=[
                params,
                {
                    "default_nav_to_pose_bt_xml": str(config / "pose.xml"),
                    "default_nav_through_poses_bt_xml": str(config / "through.xml"),
                },
            ],
        ),
        manager(
            "navigation_lifecycle",
            ["controller_server", "planner_server", "bt_navigator"],
        ),
    ]
    return LaunchDescription(nodes)
