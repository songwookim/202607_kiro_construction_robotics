"""Run the local v5 model and the delivered H-beam scan server without a GUI."""

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def _include(package, filename, **arguments):
    launch_file = Path(get_package_share_directory(package)) / "launch" / filename
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(str(launch_file)),
                                    launch_arguments=arguments.items())


def _setup(context):
    def value(name):
        return LaunchConfiguration(name).perform(context)

    mode = value("expected_mode")
    start_moveit = value("start_moveit") == "true"
    if start_moveit and mode == "real":
        for process in Path("/proc").iterdir():
            if not process.name.isdecimal():
                continue
            try:
                executable = (process / "cmdline").read_bytes().split(b"\0", 1)[0]
            except OSError:
                continue
            if Path(os.fsdecode(executable)).name == "ros2_control_node":
                raise RuntimeError(f"Stop the existing ros2_control_node (PID {process.name}) before H-beam bringup")
    fake = str(mode == "simulation").lower()
    actions = [
        _include("hongik_scan_ros", "hongik_moveit.launch.py", expected_mode=mode,
                 platform_config=value("platform_config"), calib_file=value("calib_file"), out_root=value("out_root"),
                 sensor_ip=value("sensor_ip"), sensor_port=value("sensor_port"), numeric_site="",
                 confirm_mode="each", pass_execution="false", r5_python=os.environ["R5_PYTHON"],
                 r5_native_environment=os.environ["R5_NATIVE_ENVIRONMENT"]),
    ]
    if start_moveit:
        actions.insert(0, _include("construct_moveit_config", "moveit.launch.py", robot_model="hongik_v5",
                                  hbeam_dynamic_scene="true", use_rviz=value("use_rviz"), execute_motion="true",
                                  hbeam_mock_reference=value("mock_reference"),
                                  hbeam_placement=value("hbeam_placement"),
                                  use_fake_left_hardware=fake, use_fake_right_hardware=fake, use_fake_head_hardware="true"))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("platform_config"),
        DeclareLaunchArgument("calib_file"),
        DeclareLaunchArgument("out_root"),
        DeclareLaunchArgument("start_moveit", default_value="true", choices=["true", "false"]),
        DeclareLaunchArgument("expected_mode", default_value="simulation", choices=["simulation", "real"]),
        DeclareLaunchArgument("use_rviz", default_value="false"),
        DeclareLaunchArgument("sensor_ip", default_value="127.0.0.1"),
        DeclareLaunchArgument("sensor_port", default_value="0"),
        DeclareLaunchArgument("mock_reference", default_value=""),
        DeclareLaunchArgument("hbeam_placement", default_value=""),
        OpaqueFunction(function=_setup),
    ])
