import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    OpaqueFunction,
    RegisterEventHandler,
)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare
from moveit_configs_utils import MoveItConfigsBuilder


right_robot_ip = LaunchConfiguration("right_robot_ip")
left_robot_ip = LaunchConfiguration("left_robot_ip")
fake_sensor_commands = LaunchConfiguration("fake_sensor_commands")
use_fake_left_hardware = LaunchConfiguration("use_fake_left_hardware")
use_fake_right_hardware = LaunchConfiguration("use_fake_right_hardware")
use_fake_head_hardware = LaunchConfiguration("use_fake_head_hardware")
cb_simulation = LaunchConfiguration("cb_simulation")
use_rviz = LaunchConfiguration("use_rviz")
execute_motion = LaunchConfiguration("execute_motion")
robot_model = LaunchConfiguration("robot_model")
hbeam_dynamic_scene = LaunchConfiguration("hbeam_dynamic_scene")
hbeam_mock_reference = LaunchConfiguration("hbeam_mock_reference")
hbeam_placement = LaunchConfiguration("hbeam_placement")
hbeam_web_session = LaunchConfiguration("hbeam_web_session")
hbeam_model = LaunchConfiguration("hbeam_model")

# Select the matching geometry and collision matrix together.
ROBOT_MODEL_FILES = {
    "hongik_v4": (
        "config/construct_robot_0528_hongik_v4.urdf.xacro",
        "config/construct_robot_0528_hongik_v4.srdf",
    ),
    "hongik_v5": (
        "config/construct_robot_0528_hongik_v5.urdf.xacro",
        "config/construct_robot_0528_hongik_v5.srdf",
    ),
}


def generate_launch_description():
    declared_arguments = [
        DeclareLaunchArgument(
            "rviz_config",
            default_value="moveit.rviz",
            description="RViz configuration file",
        ),
        DeclareLaunchArgument(
            "left_robot_ip",
            default_value="192.168.1.11",
            description="Left RB Cobot Control Box IP address",
        ),
        DeclareLaunchArgument(
            "right_robot_ip",
            default_value="192.168.1.12",
            description="Right RB Cobot Control Box IP address",
        ),
        DeclareLaunchArgument(
            "fake_sensor_commands",
            default_value="false",
            description="True when use fake sensor commands",
        ),
        DeclareLaunchArgument("use_fake_left_hardware", default_value="false"),
        DeclareLaunchArgument(
            "use_fake_right_hardware",
            default_value="false",
        ),
        DeclareLaunchArgument("use_fake_head_hardware", default_value="false"),
        DeclareLaunchArgument(
            "use_rviz",
            default_value="true",
            description="Start RViz",
        ),
        DeclareLaunchArgument(
            "execute_motion",
            default_value="true",
            description="Allow MoveIt trajectory execution on controllers",
        ),
        DeclareLaunchArgument(
            "cb_simulation",
            default_value="false",
            description="Use the RB Control Box simulation mode",
        ),
        DeclareLaunchArgument(
            "robot_model",
            default_value="hongik_v4",
            choices=list(ROBOT_MODEL_FILES),
            description="Robot model: hongik_v4 or hongik_v5 (EOAT2 and H-beam)",
        ),
        DeclareLaunchArgument(
            "hbeam_dynamic_scene", default_value="false", choices=["true", "false"],
            description="Use the sensed H-beam planning scene with hongik_v5",
        ),
        DeclareLaunchArgument(
            "hbeam_mock_reference", default_value="",
            description="Optional taught right-arm initial posture for H-beam mock hardware",
        ),
        DeclareLaunchArgument("hbeam_placement", default_value="", description="Applied H-beam landmark placement YAML"),
        DeclareLaunchArgument("hbeam_web_session", default_value="", description="Scan session for 3G collision geometry"),
        DeclareLaunchArgument(
            "hbeam_model", default_value="on", choices=["on", "off"],
            description="hongik_v5: off = the H-beam model's visual and collision geometry left out (frame kept)",
        ),
    ]
    return LaunchDescription(
        declared_arguments + [OpaqueFunction(function=launch_setup)]
    )


def _seed_hbeam_mock_hardware(robot, path):
    plugins = robot.findall("ros2_control/hardware/plugin")
    if len(plugins) != 3 or any(p.text != "mock_components/GenericSystem" for p in plugins):
        raise ValueError("A mock reference requires all hardware to use GenericSystem")
    reference = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    names = reference["joint_names"]
    positions = reference["joints_rad"]
    expected = {f"right_manipulator_joint{i}" for i in range(1, 7)}
    if (reference.get("schema") != "hongik.cell_reference_posture/1" or set(names) != expected
            or len(names) != len(positions) or len(names) != 6):
        raise ValueError("The mock reference must contain the six right-arm joints")
    for name, position in zip(names, positions):
        q = float(position)
        limit = robot.find(f"joint[@name='{name}']/limit")
        if not math.isfinite(q) or not float(limit.get("lower")) <= q <= float(limit.get("upper")):
            raise ValueError(f"Mock reference for {name} is outside its URDF bounds")
        joint = robot.find(f"ros2_control/joint[@name='{name}']")
        joint.find("param[@name='initial_position']").text = str(q)
        joint.find("state_interface[@name='position']/param[@name='initial_value']").text = str(q)


def _hbeam_robot_description(description, mock_reference, *, dynamic_scene=True, placement=None):
    robot = ET.fromstring(description)
    beam = robot.find("link[@name='hongik_hbeam_link']")
    if beam is None:
        raise ValueError("hongik_v5 has no hongik_hbeam_link")
    if dynamic_scene:
        # The standalone sensing stack gets its collision geometry from the placed design model.
        for geometry in (*beam.findall("visual"), *beam.findall("collision")):
            beam.remove(geometry)
    if mock_reference:
        _seed_hbeam_mock_hardware(robot, mock_reference)
    if placement is not None:
        from construct_robot.core.hbeam_placement import move_hbeam_joint

        move_hbeam_joint(robot, placement)
    return ET.tostring(robot, encoding="unicode")


def _with_wire_stickout(description, stickout_mm):
    length = float(stickout_mm) * .001
    if not .005 <= length <= .040:
        raise ValueError("CONSTRUCT_HBEAM_WIRE_STICKOUT_MM must be between 5 and 40 mm")
    robot = ET.fromstring(description)
    wire = robot.find("link[@name='hongik_welding_wire_link']")
    if wire is None:
        raise ValueError("A wire stick-out override requires the hongik_v5 wire link")
    for kind in ("visual", "collision"):
        geometry = wire.find(kind)
        geometry.find("geometry/cylinder").set("length", f"{length:g}")
        geometry.find("origin").set("xyz", f"0 0 {length / 2:g}")
    for name in ("hongik_wire_tip_joint", "hongik_weld_joint"):
        robot.find(f"joint[@name='{name}']/origin").set("xyz", f"0 0 {length:g}")
    return ET.tostring(robot, encoding="unicode")


def launch_setup(_context):
    execution_enabled = execute_motion.perform(_context).strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    model_name = robot_model.perform(_context)
    wire_stickout = os.environ.get("CONSTRUCT_HBEAM_WIRE_STICKOUT_MM", "").strip()
    if wire_stickout and model_name != "hongik_v5":
        raise ValueError("CONSTRUCT_HBEAM_WIRE_STICKOUT_MM requires robot_model:=hongik_v5")
    urdf_file, srdf_file = ROBOT_MODEL_FILES[model_name]
    dynamic_hbeam = hbeam_dynamic_scene.perform(_context) == "true"
    mock_reference = hbeam_mock_reference.perform(_context)
    placement_path = hbeam_placement.perform(_context)
    placement = None
    if placement_path:
        doc = yaml.safe_load(Path(placement_path).read_text(encoding="utf-8"))
        if doc.get("landmark_fit", {}).get("mode") == "real" and doc.get("placeholder") is False:
            if model_name != "hongik_v5":
                raise ValueError("H-beam landmark placement requires robot_model:=hongik_v5")
            placement = doc
    # operator 2026-11-24 "h형강 urdf에 이제 off": no H-beam geometry in RViz / MoveIt; hongik_hbeam_link stays as a frame
    hide_hbeam = hbeam_model.perform(_context) == "off" and model_name == "hongik_v5"
    if dynamic_hbeam and model_name != "hongik_v5":
        raise ValueError("hbeam_dynamic_scene requires robot_model:=hongik_v5")
    if mock_reference and model_name != "hongik_v5":
        raise ValueError("hbeam_mock_reference requires robot_model:=hongik_v5")
    mappings = {
        "left_robot_ip": left_robot_ip,
        "right_robot_ip": right_robot_ip,
        "fake_sensor_commands": fake_sensor_commands,
        "cb_simulation": cb_simulation,
        "use_fake_left_hardware": use_fake_left_hardware,
        "use_fake_right_hardware": use_fake_right_hardware,
        "use_fake_head_hardware": use_fake_head_hardware,
    }
    if dynamic_hbeam or hide_hbeam or mock_reference or placement is not None or wire_stickout:
        # Resolve the xacro to XML now, so every node receives the same model.
        mappings = {name: value.perform(_context) for name, value in mappings.items()}

    moveit_builder = (
        MoveItConfigsBuilder(
            "construct_robot_0528",
            package_name="construct_moveit_config",
        )
        .robot_description(
            file_path=urdf_file,
            mappings=mappings,
        )
        .robot_description_semantic(
            file_path=srdf_file
        )
        .planning_scene_monitor(
            publish_robot_description=True,
            publish_robot_description_semantic=True,
        )
        .planning_pipelines(
            pipelines=(
                ["ompl", "chomp", "pilz_industrial_motion_planner"]
                if execution_enabled
                else ["ompl"]
            )
        )
    )
    if execution_enabled:
        moveit_builder = moveit_builder.trajectory_execution(
            file_path="config/moveit_controllers.yaml"
        )
    else:
        moveit_builder = moveit_builder.trajectory_execution(
            file_path="config/plan_only_controllers.yaml",
            moveit_manage_controllers=False,
        )
    moveit_config = moveit_builder.to_moveit_configs()
    if dynamic_hbeam or hide_hbeam or mock_reference or placement is not None:
        moveit_config.robot_description["robot_description"] = _hbeam_robot_description(
            moveit_config.robot_description["robot_description"], mock_reference,
            dynamic_scene=dynamic_hbeam or hide_hbeam, placement=placement)
    planning_description = moveit_config.robot_description
    description_publication = {}
    session_path = hbeam_web_session.perform(_context)
    if session_path and not (dynamic_hbeam or hide_hbeam) and model_name == "hongik_v5":
        from construct_robot.application.hbeam_collision import web_collision_model

        try:
            model = web_collision_model(planning_description["robot_description"], Path(session_path))
        except (OSError, ValueError, KeyError, TypeError) as error:
            model = None
            print(f"[H-beam] 3G planning collision placement was rejected: {error}", flush=True)
        if model is not None:
            xml, reference, pieces = model
            planning_description = {"robot_description": xml}
            # Keep the sensor's reference URDF on robot_state_publisher, with the same fixed-link frames.
            description_publication = {"publish_robot_description": False}
            print(f"[H-beam] 3G planning collision placement from {reference}: {', '.join(pieces)}", flush=True)
    if wire_stickout:
        # Apply after the optional 3G collision registration, which consumes the reference URDF.
        descriptions = [moveit_config.robot_description]
        if planning_description is not moveit_config.robot_description:
            descriptions.append(planning_description)
        for model in descriptions:
            model["robot_description"] = _with_wire_stickout(model["robot_description"], wire_stickout)
        print(f"[H-beam] Wire collision, visual and tip frames: {float(wire_stickout):g} mm", flush=True)
    # Start the actual move_group node/action server
    run_move_group_node = Node(
        package="moveit_ros_move_group",
        executable="move_group",
        output="screen",
        parameters=[
            moveit_config.to_dict(),
            planning_description,
            description_publication,
            {
                "allow_trajectory_execution": ParameterValue(
                    execute_motion,
                    value_type=bool,
                )
            },
        ],
    )

    rviz_base = LaunchConfiguration("rviz_config")
    rviz_config = PathJoinSubstitution(
        [FindPackageShare("construct_moveit_config"), "config", rviz_base]
    )

    # RViz
    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="log",
        condition=IfCondition(use_rviz),
        arguments=["-d", rviz_config],
        parameters=[
            planning_description,
            moveit_config.robot_description_semantic,
            moveit_config.robot_description_kinematics,
            moveit_config.planning_pipelines,
            moveit_config.joint_limits,
        ],
    )

    # Compatibility aliases for planning-scene publishers which still use the
    # lowercase legacy frame names. The URDF root/planning frame is "World".
    world_alias_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="world_alias_static_transform_publisher",
        output="log",
        arguments=["--frame-id", "World", "--child-frame-id", "world"],
    )
    link0_alias_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="link0_alias_static_transform_publisher",
        output="log",
        arguments=["--frame-id", "World", "--child-frame-id", "link0"],
    )

    # Publish TF
    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot_state_publisher",
        output="both",
        parameters=[
            moveit_config.robot_description,
            {
                # 100 Hz on the 125 Hz /joint_states = every 2nd message, ~62 Hz /tf (was 200 = every message, 135 Hz).
                # Every Python /tf listener (GUI ~37 % of a core at 135 Hz, RViz, the Hongik feedback monitor that only
                # reads static frames) pays per message; the GUI's weld TCP sampling runs at ~51 Hz (operator 2026-11-29).
                "publish_frequency": 100.0,
            },
        ],
    )

    # Start controllers for all registered arm and Kaiser head interfaces.
    ros2_controllers_path = os.path.join(
        get_package_share_directory("construct_moveit_config"),
        "config",
        "ros2_controllers.yaml",
    )
    ros2_control_node = Node(
        package="controller_manager",
        executable="ros2_control_node",
        parameters=[moveit_config.robot_description, ros2_controllers_path],
        output="both",
    )

    # This package's controller spawner applies one configurable timeout to
    # load, configure, and activate calls. Humble's stock executable does not
    # apply --service-call-timeout consistently to all three operations.
    controllers = ["joint_state_broadcaster"]
    if execution_enabled:
        controllers.extend(
            [
                "right_manipulator_controller",
                "left_manipulator_controller",
                "robot_head_controller",
            ]
        )

    controllers_spawner = Node(
        package="construct_robot",
        executable="controller_spawner",
        arguments=[
            *controllers,
            "--controller-manager",
            "/controller_manager",
            "--response-timeout",
            "90",
        ],
    )
    velocity_controllers_spawner = Node(
        package="construct_robot",
        executable="controller_spawner",
        arguments=[
            "left_cartesian_velocity_controller",
            "right_cartesian_velocity_controller",
            "--inactive",
            "--controller-manager",
            "/controller_manager",
            "--response-timeout",
            "90",
        ],
    )

    # Keyboard teaching streams Cartesian jogs into each arm's JTC (RB stays
    # in Servo-J); see construct_robot/nodes/keyboard_jog_node.py.
    keyboard_jog_node = Node(
        package="construct_robot",
        executable="keyboard_jog_node",
        output="log",
        parameters=[moveit_config.robot_description],
    )

    nodes_to_start = [
        rviz_node,
        world_alias_tf,
        link0_alias_tf,
        robot_state_publisher,
        ros2_control_node,
        controllers_spawner,
    ]

    if execution_enabled and not dynamic_hbeam:
        nodes_to_start.append(
            RegisterEventHandler(
                OnProcessExit(
                    target_action=controllers_spawner,
                    on_exit=[velocity_controllers_spawner],
                )
            )
        )
        nodes_to_start.append(
            RegisterEventHandler(
                OnProcessExit(
                    target_action=velocity_controllers_spawner,
                    on_exit=[run_move_group_node, keyboard_jog_node],
                )
            )
        )
    else:
        nodes_to_start.append(
            RegisterEventHandler(
                OnProcessExit(
                    target_action=controllers_spawner,
                    on_exit=[run_move_group_node],
                )
            )
        )

    return nodes_to_start
