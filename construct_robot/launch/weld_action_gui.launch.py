"""User-facing welding application with the complete motion stack."""

import os
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    OpaqueFunction,
    SetEnvironmentVariable,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (
    EnvironmentVariable,
    LaunchConfiguration,
    PythonExpression,
)
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

LAUNCH_ARGUMENTS = (
    ("left_robot_ip", "192.168.1.11", "Left RB control box IP address"),
    ("right_robot_ip", "192.168.1.12", "Right RB control box IP address"),
    ("execute_motion", "true", "Allow controller trajectory execution"),
    ("use_rviz", "true", "Start RViz"),
    ("rviz_config", "moveit.rviz", "RViz configuration filename"),
    ("cb_simulation", "false", "Use RB control box simulation mode"),
    ("fake_sensor_commands", "false", "Expose fake sensor commands"),
    ("use_fake_left_hardware", "false", "Use mock left-arm hardware"),
    ("use_fake_right_hardware", "false", "Use mock right-arm hardware"),
    ("use_fake_head_hardware", "false", "Use mock head hardware"),
    ("robot_model", "hongik_v5", "Robot model: hongik_v4 or hongik_v5 (EOAT2 and H-beam)"),
    ("hbeam_sensing", "auto", "H-beam sensing: auto on v5, off, simulation, or real"),
    ("hbeam_mock_reference", "", "Optional reference posture YAML for H-beam simulation"),
    ("hbeam_model", "auto", "H-beam model in the robot model: auto (config/hbeam_model.yaml), on, off"),
    (
        "keyboard_teaching_backend",
        "servo",
        "Keyboard teaching: servo (Servo-J jog streaming on the JTC) or native_jog",
    ),
    ("debug_gui", "false", "Wait for a debugger on the weld GUI"),
    ("debug_gui_port", "5678", "debugpy port for the weld GUI"),
    (
        "debug_cartesian_server",
        "false",
        "Wait for a debugger on the Cartesian server",
    ),
    (
        "debug_cartesian_server_port",
        "5679",
        "debugpy port for the Cartesian server",
    ),
    ("hicomm_source_ip", "192.168.1.2", "Local Hi-COMM interface IP"),
    ("hicomm_welder_ip", "192.168.1.10", "Hi-COMM controller IP"),
    ("hicomm_port", "60000", "Hi-COMM controller TCP port"),
    ("fastech_ip", "192.168.0.3", "Fastech Ezi-IO IP address"),
    ("fastech_board_id", "0", "Fastech Ezi-IO board ID"),
    ("fastech_poll_period_s", "0.01", "Fastech I/O polling period"),
    ("fastech_touch_input_channel", "4", "Fastech physical touch DI channel"),
    ("fastech_reconnect_period_s", "1.0", "Fastech reconnect period"),
    ("fastech_auto_connect", "true", "Connect Fastech at startup"),
    (
        "wide_sensing_result_topic",
        "/wide_sensing/output/result",
        "Wide Sensing weld-segment result topic",
    ),
)
MOVEIT_ARGUMENTS = (
    "left_robot_ip",
    "right_robot_ip",
    "execute_motion",
    "use_rviz",
    "rviz_config",
    "cb_simulation",
    "fake_sensor_commands",
    "use_fake_left_hardware",
    "use_fake_right_hardware",
    "use_fake_head_hardware",
    "robot_model",
)


def _debugpy_prefix(enabled_argument, port_argument):
    python_executable = EnvironmentVariable(
        "CONSTRUCT_ROBOT_PYTHON",
        default_value="/usr/bin/python3",
    )
    return PythonExpression([
        "'",
        python_executable,
        " -m debugpy --listen 127.0.0.1:",
        LaunchConfiguration(port_argument),
        " --wait-for-client' if '",
        LaunchConfiguration(enabled_argument),
        "' == 'true' else ''",
    ])


def _launch_parameters(*specifications):
    """Map explicit (parameter, launch argument, type) rows to typed values."""
    return {
        parameter: ParameterValue(LaunchConfiguration(argument), value_type=value_type)
        for parameter, argument, value_type in specifications
    }


def _check_existing_controller_manager(context, proc_root="/proc"):
    """Reject duplicate local hardware stacks before launching any nodes."""
    for process in Path(proc_root).iterdir():
        if not process.name.isdigit() or int(process.name) == os.getpid():
            continue
        try:
            argv = [os.fsdecode(arg) for arg in (process / "cmdline").read_bytes().split(b"\0") if arg]
        except (OSError, PermissionError):
            continue  # Processes can exit while /proc is being inspected.
        if not argv:
            continue
        executable = os.path.basename(argv[0])
        if executable == "ros2_control_node":
            raise RuntimeError(
                f"ros2_control_node is already running (PID {process.name}). "
                "Stop the previous robot launch with Ctrl+C before starting "
                "weld_action_gui.launch.py again."
            )
        # The parent can outlive a crashed controller and leave MoveIt and Fastech running.
        ros2 = 0 if executable == "ros2" else 1
        if len(argv) > ros2 + 2 and os.path.basename(argv[ros2]) == "ros2" and argv[ros2 + 1] == "launch":
            launch_args = argv[ros2 + 2:]
            package_launch = launch_args[:2] == ["construct_robot", "weld_action_gui.launch.py"]
            file_launch = os.path.basename(launch_args[0]) == "weld_action_gui.launch.py"
            if package_launch or file_launch:
                raise RuntimeError(
                    f"The previous weld_action_gui.launch.py is still running (PID {process.name}). "
                    "Stop it with Ctrl+C before starting another robot launch."
                )
    return []


def hbeam_model_setting(requested, config=None):
    """'on' / 'off' for moveit.launch hbeam_model. auto: construct_description/config/hbeam_model.yaml 'enabled'
    (operator 2026-11-24: off; no file = on, as before)."""
    if requested in ("on", "off"):
        return requested
    if requested != "auto":
        raise RuntimeError("hbeam_model requires auto, on, or off")
    if config is None:
        from construct_robot.io.teaching_yaml import teaching_config_dir
        config = Path(teaching_config_dir()) / "hbeam_model.yaml"
    config = Path(config)
    if not config.is_file():
        return "on"
    doc = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
    return "on" if doc.get("enabled", True) else "off"


def _development_wire_stickout_mm(offset=None):
    """The Connection tab's wire stick-out ('23') when CONSTRUCT_HBEAM_WIRE_STICKOUT_MM is unset, else None (an
    explicit environment value wins; no readable stick-out keeps the URDF wire)."""
    if os.environ.get("CONSTRUCT_HBEAM_WIRE_STICKOUT_MM", "").strip():
        return None
    if offset is None:
        from construct_robot.io.teaching_yaml import teaching_config_dir
        offset = Path(teaching_config_dir()) / "scan_teaching" / "wire_tip_offset.yaml"
    try:
        length = float((yaml.safe_load(Path(offset).read_text(encoding="utf-8")) or {})["stickout_mm"])
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError):
        return None
    if not 5. <= length <= 40.:
        return None
    return f"{length:g}"


def _motion_stack(context, moveit_file):
    def value(name):
        return LaunchConfiguration(name).perform(context)

    requested = value("hbeam_sensing")
    arguments = {name: value(name) for name in MOVEIT_ARGUMENTS}
    if requested not in {"auto", "off", "simulation", "real"}:
        raise RuntimeError("hbeam_sensing requires auto, off, simulation, or real")
    project = Path(__file__).resolve().parents[2]
    tool = Path(os.environ.get("CONSTRUCT_HBEAM_TOOL", project / "tools/hbeam")).expanduser().resolve()
    prefix = Path(os.environ.get("HONGIK_HBEAM_PREFIX", Path.home() / ".local/share/construct_robot_ros2/hongik_hbeam_01659f8")).expanduser()
    site = Path(os.environ.get("HONGIK_HBEAM_SITE", prefix / "kiro_site/site.yaml")).expanduser()
    ready = arguments["robot_model"] == "hongik_v5" and all(path.is_file() for path in (tool, prefix / "env.bash", site))
    mock = all(arguments[f"use_fake_{side}_hardware"] == "true" for side in ("left", "right", "head"))
    mode = requested
    if requested == "auto":
        mode = ("simulation" if mock else "real") if ready else "off"
    if mode != "off" and not ready:
        raise RuntimeError("H-beam sensing requires hongik_v5, the Hongik bundle and tools/hbeam prepare")
    reference = value("hbeam_mock_reference")
    if reference and mode != "simulation":
        raise RuntimeError("hbeam_mock_reference requires simulation mode")
    if requested == "simulation":
        arguments.update(use_fake_left_hardware="true", use_fake_right_hardware="true", use_fake_head_hardware="true")
    elif requested == "real" and mock:
        raise RuntimeError("hbeam_sensing:=real requires the real controller configuration")
    arguments["hbeam_model"] = hbeam_model_setting(value("hbeam_model"))
    if mode == "real" and arguments["hbeam_model"] == "on":
        arguments["hbeam_web_session"] = str(Path.home() / "scan_data/hbeam_session")
    actions = [SetEnvironmentVariable("CONSTRUCT_HBEAM_MODE", mode)]
    if arguments["robot_model"] == "hongik_v5" and site.is_file():
        site_data = yaml.safe_load(site.read_text(encoding="utf-8")) or {}
        placement = (site.parent / site_data.get("placement", "placement.yaml")).resolve()
        if placement.is_file():
            arguments["hbeam_placement"] = str(placement)
        actions.append(SetEnvironmentVariable("CONSTRUCT_HBEAM_PLACEMENT", str(placement)))
    if mode != "off":
        if stickout := _development_wire_stickout_mm():
            # operator 2026-11-28: the wire model follows the Connection tab's stick-out (it was
            # CONSTRUCT_HBEAM_WIRE_STICKOUT_MM=20 by hand); an explicit environment value still wins
            os.environ["CONSTRUCT_HBEAM_WIRE_STICKOUT_MM"] = stickout
            actions.append(SetEnvironmentVariable("CONSTRUCT_HBEAM_WIRE_STICKOUT_MM", stickout))
            print(f"[H-beam] Wire stick-out from the Connection tab: {stickout} mm", flush=True)
        arguments["hbeam_mock_reference"] = reference
        actions.extend([
            SetEnvironmentVariable("CONSTRUCT_HBEAM_TOOL", str(tool)),
            SetEnvironmentVariable("HONGIK_HBEAM_SHARED_SCENE", "1"),
            ExecuteProcess(cmd=[str(tool), "server", "--mode", mode], name="hongik_hbeam_server",
                           additional_env={"HONGIK_HBEAM_INHERIT_DOMAIN": "1"}, output="screen"),
        ])
    actions.append(IncludeLaunchDescription(PythonLaunchDescriptionSource(moveit_file),
                                           launch_arguments=arguments.items()))
    return actions


def generate_launch_description():
    declarations = [
        DeclareLaunchArgument(
            name,
            default_value=default,
            description=description,
        )
        for name, default, description in LAUNCH_ARGUMENTS
    ]

    moveit_share = get_package_share_directory("construct_moveit_config")
    moveit = OpaqueFunction(function=_motion_stack,
                            kwargs={"moveit_file": os.path.join(moveit_share, "launch", "moveit.launch.py")})
    execute_motion = LaunchConfiguration("execute_motion")
    cartesian_server = Node(
        package="construct_robot",
        executable="cartesian_path_server",
        output="screen",
        prefix=_debugpy_prefix(
            "debug_cartesian_server",
            "debug_cartesian_server_port",
        ),
        parameters=[{
            "use_moveit": True,
            "execute_motion": ParameterValue(
                execute_motion,
                value_type=bool,
            ),
            "planning_frame": "World",
        }],
    )
    fastech_io = Node(
        package="construct_robot",
        executable="fastech_io_node",
        output="screen",
        parameters=[_launch_parameters(
            ("ip_address", "fastech_ip", str),
            ("board_id", "fastech_board_id", int),
            ("poll_period_s", "fastech_poll_period_s", float),
            ("touch_input_channel", "fastech_touch_input_channel", int),
            ("reconnect_period_s", "fastech_reconnect_period_s", float),
            ("auto_connect", "fastech_auto_connect", bool),
        )],
    )
    keyboard_teaching = Node(
        package="construct_robot",
        executable="keyboard_teaching_node",
        output="screen",
        # Arrow edges are published on change: the poll period is the only
        # press/release latency added before ROS.
        parameters=[{"poll_period_s": 0.002}],
    )
    gui = Node(
        package="construct_robot",
        executable="weld_action_gui",
        output="screen",
        prefix=_debugpy_prefix("debug_gui", "debug_gui_port"),
        parameters=[_launch_parameters(
            ("expected_execute_motion", "execute_motion", bool),
            ("left_robot_ip", "left_robot_ip", str),
            ("right_robot_ip", "right_robot_ip", str),
            ("use_fake_head_hardware", "use_fake_head_hardware", bool),
            ("keyboard_teaching_backend", "keyboard_teaching_backend", str),
            ("hicomm_source_ip", "hicomm_source_ip", str),
            ("hicomm_welder_ip", "hicomm_welder_ip", str),
            ("hicomm_port", "hicomm_port", int),
            ("fastech_ip", "fastech_ip", str),
            ("fastech_board_id", "fastech_board_id", int),
            ("fastech_poll_period_s", "fastech_poll_period_s", float),
            ("wide_sensing_result_topic", "wide_sensing_result_topic", str),
        )],
    )
    # Avoid stale Fast DDS shared-memory locks by keeping the complete launch
    # on localhost UDP. These actions must precede all included nodes.

    # export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
    # export FASTDDS_BUILTIN_TRANSPORTS=UDPv4
    # export ROS_LOCALHOST_ONLY=1
    force_udp_transport = SetEnvironmentVariable(
        "FASTDDS_BUILTIN_TRANSPORTS",
        "UDPv4",
    )
    local_ros_graph = SetEnvironmentVariable(
        "ROS_LOCALHOST_ONLY",
        "1",
    )
    return LaunchDescription(
        [OpaqueFunction(function=_check_existing_controller_manager),
         force_udp_transport, local_ros_graph]
        + declarations
        + [
            moveit,
            cartesian_server,
            fastech_io,
            keyboard_teaching,
            gui,
        ]
    )
