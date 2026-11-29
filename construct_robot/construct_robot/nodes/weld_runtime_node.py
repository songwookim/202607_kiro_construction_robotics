"""ROS 2 runtime node used by the Tkinter weld production GUI.

Moved verbatim from ``construct_robot.gui.weld_action_gui``.  The node still
reports back to the GUI through ``self.ui.post(...)``; that relationship is
unchanged.
"""

import collections
import copy
import itertools
import math
import os
import threading
import time

import numpy as np

import rclpy
from action_msgs.srv import CancelGoal
from geometry_msgs.msg import Point, Pose, PoseArray, TransformStamped
from control_msgs.action import FollowJointTrajectory
from controller_manager_msgs.srv import ListControllers, SwitchController
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import (Constraints, DisplayTrajectory, JointConstraint, MoveItErrorCodes, PlanningScene, PlanningSceneComponents,
                             RobotTrajectory)
from moveit_msgs.srv import (ApplyPlanningScene, GetCartesianPath, GetPlanningScene, GetPositionFK, GetPositionIK,
                             GetStateValidity)
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.serialization import deserialize_message
from rbpodo_msgs.msg import SystemState
from rbpodo_msgs.srv import MoveStop, SetDigitalOutput, SetRobotPower
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Empty, Float64MultiArray, UInt8
from std_srvs.srv import SetBool, Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from trajectory_msgs.msg import JointTrajectoryPoint
from visualization_msgs.msg import Marker, MarkerArray
from wide_sensing_msgs.msg import WideSensingResult

from construct_msgs.action import CartesianPath
from construct_msgs.msg import DigitalIoState
from construct_msgs.srv import SetDigitalOutput as FastechSetDigitalOutput
from construct_robot.application.hbeam_sensing import hbeam_motion_owner
from construct_robot.core.cartesian_path_common import (
    _quaternion_rotate_vector,
    circle_waypoints,
    circular_weaving_from_path,
    linear_pose_waypoints,
    midpoint_pose,
    named_joint_motion_request,
    named_tcp_linear_waypoints,
    pose_is_valid,
    pose_with_rpy_offset,
    quaternion_angular_distance,
    scale_trajectory_speed,
    straight_waypoints,
    tip_link_for_group,
    weaving_from_path,
)
from construct_robot.core.collision_matrix import acm_allowing_everything
from construct_robot.nodes.cartesian_path_server import HBEAM_ENDPOINT_ACTION, make_weld_visualization
from construct_robot.core.trajectory_limits import straight_joint_retime
from construct_robot.core.keyboard_jog import (
    KEYBOARD_LINEAR_SPEEDS_MM_S, keyboard_velocity_vector, next_keyboard_speed,
)
from construct_robot.nodes.keyboard_servo import KeyboardServoBridge
from construct_robot.nodes.action_call import ActionCall, wait_for_future
from construct_robot.nodes.robot_model import (
    describe_fidelity,
    fetch_robot_description,
    planning_frame_chain,
    verify_path_fidelity,
)
from construct_robot.nodes.precision_sensing_test import PrecisionSensingTestBridge
from construct_robot.nodes.scanner_live import ScannerLiveBridge
from construct_robot.core.seam_geometry import (
    _pose_position_tuple,
    _unit_vector,
    wide_sensing_path_poses,
)
from construct_robot.core.task_teaching_model import (
    TCP_POSE_TEACHING_POSES,
    TOUCH_GUARDED_TEACHING_POSES,
)
from construct_robot.io.teaching_yaml import ARM_JOINT_NAMES


FASTECH_TOUCH_INPUT_PORT = 4
FASTECH_TOUCH_OUTPUT_PORT = 0

# Kept for the Controller Digital I/O test panel and later legacy inspection.
# Production touch sensing no longer consumes these Rainbow ports.
LEGACY_RAINBOW_TOUCH_INPUT_PORT = 8
LEGACY_RAINBOW_TOUCH_OUTPUT_PORT = 4
# system_state: decode 1 in N of the driver's 125 Hz per arm (25 Hz); see WeldGuiNode._system_state_raw_callback
SYSTEM_STATE_DECIMATION = 5

HEAD_JOINT_NAME_ORDER = (
    "robot_head_rev_joint1",
    "robot_head_rev_joint2",
)
HEAD_JOINT_NAMES = frozenset(HEAD_JOINT_NAME_ORDER)
CONTROLLED_JOINT_NAMES = {
    **ARM_JOINT_NAMES,
    "head": HEAD_JOINT_NAMES,
}
CONTROLLER_NAMES = {
    "left": "left_manipulator_controller",
    "right": "right_manipulator_controller",
    "head": "robot_head_controller",
}
KEYBOARD_VELOCITY_CONTROLLER_NAMES = {
    "left": "left_cartesian_velocity_controller",
    "right": "right_cartesian_velocity_controller",
}

# The RB jog command is latched in the controller.  Keep a ROS-thread
# deadman independent of Tk so a delayed/missed KeyRelease cannot leave it
# running.  Tk refreshes this lease only while a direction key is held.
KEYBOARD_VELOCITY_DEADMAN_TIMEOUT_S = 0.25
KEYBOARD_VELOCITY_INITIAL_DEADMAN_TIMEOUT_S = 0.80
KEYBOARD_ZERO_BURST_COUNT = 5
KEYBOARD_TF_LOOKUP_TIMEOUT_S = 0.05
KEYBOARD_ARROW_KEYS = {0x01: "Left", 0x02: "Right", 0x04: "Up", 0x08: "Down"}
# The GUI re-publishes its keyboard-jog context every Tk bridge cycle (10 ms)
# and at once on focus loss.  The live GUI's Tk loop lags 0.1-0.4 s under
# load; a tighter limit (0.15 s) sent ~45% of presses to the slow Tk path.
# Tk still re-checks every interlock and stops a jog it would not allow.
KEYBOARD_FAST_CONTEXT_MAX_AGE_S = 1.0
# A held key renews its deadman lease from an older context: the release
# itself is handled in the ROS thread, so a GUI hiccup must not stop the jog.
KEYBOARD_FAST_REFRESH_MAX_AGE_S = 2.0
# Axis keys (GUI keyboard_jog_selection_key), by X11 character code.
KEYBOARD_SELECTION_KEYS = {
    ord("1"): "X", ord("2"): "Y", ord("3"): "Z", ord("4"): "RX", ord("5"): "RY",
    ord("6"): "RZ", ord("7"): "XY", ord("8"): "XZ", ord("9"): "YZ",
    ord("a"): "RX/RY", ord("s"): "RX/RZ", ord("d"): "RY/RZ",
}
# "servo": keyboard_jog_node streams into the active JTC (RB stays in Servo-J).
# "native_jog": exchange JTC for the Cartesian velocity controller (jog_robot_l).
KEYBOARD_TEACHING_BACKENDS = ("servo", "native_jog")


ARM_JOINT_LIMIT_RAD = 6.283          # RB20 joints: +-360 deg (URDF)


def nearest_joint_turn(value, seed, limit=ARM_JOINT_LIMIT_RAD):
    """The same joint angle +- full turns closest to seed within +-limit (KDL may return a solution one turn away:
    the same pose, but the joint would spin 360 deg to reach it)."""
    best = float(value)
    for turns in range(-2, 3):
        candidate = float(value) + turns * 2.0 * math.pi
        if abs(candidate) <= limit + 1e-9 and abs(candidate - seed) < abs(best - seed):
            best = candidate
    return best


# A seeded IK solution farther than this from its seed is another arm branch: joints 1-3 (shoulder / elbow) 60 deg,
# the wrist joints 4-6 150 deg (a 40 deg torch tilt legitimately turns the wrist a lot).
IK_SEED_MAX_JUMP_RAD = tuple(math.radians(v) for v in (60.0, 60.0, 60.0, 150.0, 150.0, 150.0))
# Touch stop ladder (2026-11-12 02:30): repeat the controller cancel this often for a goal dispatched after the edge,
# and confirm standstill against the window's start (0.5 mm/s moves a joint ~1e-5 rad per 20 ms sample).
TOUCH_CANCEL_REPEATS = 3
TOUCH_CANCEL_REPEAT_S = 0.15
TOUCH_STANDSTILL_DRIFT_RAD = 5e-5

def spin_side_node(name):
    """A small node spun by its own thread for high-rate or latency-critical input.

    Every wake-up of the GUI node's executor rebuilds a wait set over its ~60
    clients, action clients and services (~3 ms in rclpy on the Jetson), and
    the GIL is shared with Tk.  /joint_states at 125 Hz alone kept that
    executor ~40% busy, delaying keyboard callbacks and starving Tk.
    """
    node = rclpy.create_node(name, start_parameter_services=False, enable_rosout=False)
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    def spin():
        try:
            executor.spin()
        except ExternalShutdownException:
            pass

    threading.Thread(target=spin, name=name, daemon=True).start()
    return node


class WeldGuiNode(Node):
    """ROS interface used by the editable weld-path GUI."""

    def __init__(self, ui):
        super().__init__("weld_action_gui")
        self.ui = ui
        self.declare_parameter("expected_execute_motion", True)
        self.declare_parameter("robot_feedback_timeout", 5.0)
        self.declare_parameter("left_robot_ip", "192.168.1.11")
        self.declare_parameter("right_robot_ip", "192.168.1.12")
        self.declare_parameter("use_fake_head_hardware", False)
        self.declare_parameter("hicomm_source_ip", "192.168.1.2")
        self.declare_parameter("hicomm_welder_ip", "192.168.1.10")
        self.declare_parameter("hicomm_port", 60000)
        self.declare_parameter("fastech_ip", "192.168.0.3")
        self.declare_parameter("fastech_board_id", 0)
        self.declare_parameter("fastech_poll_period_s", 0.01)
        self.declare_parameter(
            "wide_sensing_result_topic",
            "/wide_sensing/output/result",
        )
        self.declare_parameter("keyboard_teaching_backend", "servo")
        self.cartesian_motion_client = ActionClient(
            self, CartesianPath, "cartesian_path"
        )
        self.hbeam_endpoint_motion_client = ActionClient(self, CartesianPath, HBEAM_ENDPOINT_ACTION)
        self.plate_cartesian_motion_client = ActionClient(self, CartesianPath, "cartesian_path_plate")
        self.plate_p1_cartesian_motion_client = ActionClient(self, CartesianPath, "cartesian_path_plate_p1")
        self.move_group_client = ActionClient(
            self,
            MoveGroup,
            "/move_action",
        )
        self.execute_trajectory_client = ActionClient(
            self,
            ExecuteTrajectory,
            "/execute_trajectory",
        )
        self.cartesian_planning_client = self.create_client(
            GetCartesianPath,
            "/compute_cartesian_path",
        )
        self.ik_client = self.create_client(GetPositionIK, "/compute_ik")
        self.state_validity_client = self.create_client(GetStateValidity, "/check_state_validity")
        self.get_scene_client = self.create_client(GetPlanningScene, "/get_planning_scene")
        self.apply_scene_client = self.create_client(ApplyPlanningScene, "/apply_planning_scene")
        self.fk_client = self.create_client(GetPositionFK, "/compute_fk")
        self.declare_parameter("teaching_fk_tf_position_tolerance_mm", 1.0)
        self.declare_parameter("teaching_fk_tf_orientation_tolerance_deg", 0.5)
        self.declare_parameter("teaching_joint_state_max_age_ms", 250.0)
        self.declare_parameter("teaching_tf_max_age_ms", 250.0)
        self.joint_trajectory_clients = {
            "left": ActionClient(
                self,
                FollowJointTrajectory,
                "/left_manipulator_controller/follow_joint_trajectory",
            ),
            "right": ActionClient(
                self,
                FollowJointTrajectory,
                "/right_manipulator_controller/follow_joint_trajectory",
            ),
            "head": ActionClient(
                self,
                FollowJointTrajectory,
                "/robot_head_controller/follow_joint_trajectory",
            ),
        }
        self.keyboard_velocity_publishers = {
            arm: self.create_publisher(
                Float64MultiArray,
                f"/{KEYBOARD_VELOCITY_CONTROLLER_NAMES[arm]}/commands",
                1,
            )
            for arm in ("left", "right")
        }
        self.keyboard_velocity_lock = threading.Lock()
        self.keyboard_velocity_command = {
            "arm": None,
            "values": (0.0,) * 6,
            "refreshed_monotonic": time.monotonic(),
            "deadman_timeout_s": KEYBOARD_VELOCITY_INITIAL_DEADMAN_TIMEOUT_S,
            "zero_burst_remaining": 0,
        }
        # Physical arrow -> jog command stays off the Tk queue (see
        # _keyboard_fast_press) and off this node's executor: its own node and
        # thread, so no GUI callback, service response or joint-state burst
        # can delay it.
        self.keyboard_input_node = spin_side_node("weld_action_gui_keyboard")
        self.keyboard_fast_lock = threading.Lock()
        self.keyboard_fast_context = None
        # (selection, monotonic) chosen in the ROS thread until Tk's context
        # catches up (see set_keyboard_fast_context).
        self.keyboard_selection_override = None
        self.keyboard_speed_override = None
        self.keyboard_speed_generation = 0
        self.keyboard_command_key = None
        self.keyboard_command_generation = 0
        self.keyboard_physical_key = None
        self._keyboard_last_mask = 0
        self.keyboard_velocity_timer = self.keyboard_input_node.create_timer(
            0.02,
            self._publish_keyboard_velocity,
        )
        self.joint_trajectory_cancel_clients = {
            device: self.create_client(
                CancelGoal,
                f"/{CONTROLLER_NAMES[device]}/follow_joint_trajectory/"
                "_action/cancel_goal",
            )
            for device in ("left", "right", "head")
        }
        self.legacy_digital_output_client = self.create_client(
            SetDigitalOutput,
            "/right_rbpodo_hardware/set_digital_output",
        )
        self.fastech_touch_enable_client = self.create_client(
            SetBool,
            "/touch/enable",
        )
        self.fastech_set_output_client = self.create_client(
            FastechSetDigitalOutput,
            "/fastech/set_output",
        )
        self.fastech_connect_client = self.create_client(
            Trigger,
            "/fastech/connect",
        )
        self.fastech_disconnect_client = self.create_client(
            Trigger,
            "/fastech/disconnect",
        )
        self.move_stop_clients = {
            arm: self.create_client(
                MoveStop,
                f"/{arm}_rbpodo_hardware/move_stop",
            )
            for arm in ("left", "right")
        }
        self.servo_hold_release_clients = {
            arm: self.create_client(
                Trigger,
                f"/{arm}_rbpodo_hardware/release_servo_hold",
            )
            for arm in ("left", "right")
        }
        self.robot_power_clients = {
            arm: self.create_client(
                SetRobotPower,
                f"/{arm}_rbpodo_hardware/set_robot_power",
            )
            for arm in ("left", "right")
        }
        self.controller_list_client = self.create_client(
            ListControllers,
            "/controller_manager/list_controllers",
        )
        self.controller_switch_client = self.create_client(
            SwitchController,
            "/controller_manager/switch_controller",
        )
        self.tf_buffer = Buffer()
        # Own spin thread: /tf (200 Hz) must not queue behind GUI callbacks,
        # which made "current TCP" lookups hundreds of ms stale after motion.
        # The listener gets its own node: given this node, its thread would
        # spin every GUI callback too, and two executors waiting on the same
        # action clients race ("wait set index ... out of bounds"), killing
        # whichever executor thread hits it.
        self.tf_listener = TransformListener(self.tf_buffer, None, spin_thread=True)
        self.active_motion_goal = None
        self._motion_action_calls = set()
        self._motion_action_lock = threading.Lock()
        self.active_touch_probe = None
        self.touch_probe_edge_pose = None
        self.touch_probe_stop_requested = threading.Event()
        self.touch_probe_cancel_event = threading.Event()
        self.touch_probe_controller_deactivated = False
        self.touch_stop_lock = threading.Lock()
        self.active_touch_guard = None
        self.touch_guard_stop_lock = threading.Lock()
        self.touch_guard_triggered = threading.Event()
        self.touch_guard_stop_complete = threading.Event()
        self.touch_guard_stop_success = False
        self.touch_guard_use_joint_edge = False
        self.touch_guard_joint_edge = None
        self.fastech_io_connected = False
        self.fastech_touch_input_state = None
        self.node_touch_input_states = {"left": None, "right": None}
        self.fastech_touch_input_at = None        # monotonic time of the last /touch/contact sample
        self.legacy_node_touch_input_states = {"left": None, "right": None}
        self.legacy_node_digital_outputs = {"left": None, "right": None}
        self.initial_planned_trajectory = None
        self.initial_planned_pose_name = None
        self.initial_planned_group = None
        self.initial_planned_target = None
        self.latest_rviz_display = None
        self.latest_rviz_display_at = None
        self.request_execution = False
        self.execute_motion_enabled = self.get_parameter(
            "expected_execute_motion"
        ).value
        controlled_devices = ("left", "right", "head")
        self.expect_robot_feedback = {
            device: True for device in controlled_devices
        }
        self.robot_feedback_seen = {
            device: False for device in controlled_devices
        }
        self.robot_ready_reported = {
            device: False for device in controlled_devices
        }
        self.controller_states = {
            device: None for device in controlled_devices
        }
        self.keyboard_controller_states = {
            arm: None for arm in ("left", "right")
        }
        self.latest_robot_motion_state = {
            arm: None for arm in ("left", "right")
        }
        self.controller_state_future = None
        self.latest_joint_positions = {}
        backend = str(self.get_parameter("keyboard_teaching_backend").value)
        if backend not in KEYBOARD_TEACHING_BACKENDS:
            raise ValueError(
                f"keyboard_teaching_backend must be one of "
                f"{KEYBOARD_TEACHING_BACKENDS}, got {backend!r}"
            )
        self.joint_state_node = spin_side_node("weld_action_gui_joint_states")
        self.keyboard_servo = (
            KeyboardServoBridge(
                self.joint_state_node,
                {arm: CONTROLLER_NAMES[arm] for arm in ("left", "right")},
                on_status=self._keyboard_servo_status,
            )
            if backend == "servo"
            else None
        )
        self.measured_joint_snapshot_lock = threading.Lock()
        self.measured_joint_snapshots = {}
        # ~1 s of measured joints per arm (sorted names): the touch stop judges settling against the approach
        self.measured_joint_history = {arm: collections.deque(maxlen=160) for arm in CONTROLLED_JOINT_NAMES}
        self.last_measured_joints_at = {}
        self.last_motion_state_at = {}
        self.last_robot_feedback_at = {
            device: None for device in controlled_devices
        }
        startup_deadline = time.monotonic() + 90.0
        self.connection_deadline = {
            device: startup_deadline for device in controlled_devices
        }
        self.rviz_goal_refresh_pending = True
        marker_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.marker_publisher = self.create_publisher(
            MarkerArray,
            "weld_path_markers",
            marker_qos,
        )
        self.pose_publisher = self.create_publisher(
            PoseArray,
            "weld_6d_poses",
            marker_qos,
        )
        self.display_trajectory_publisher = self.create_publisher(
            DisplayTrajectory,
            "/display_planned_path",
            marker_qos,
        )
        self.create_subscription(
            DisplayTrajectory,
            "/display_planned_path",
            self._display_trajectory_received,
            marker_qos,
        )
        self.rviz_goal_refresh_publisher = self.create_publisher(
            Empty,
            "/rviz/moveit/update_goal_state",
            QoSProfile(
                depth=1,
                reliability=ReliabilityPolicy.BEST_EFFORT,
            ),
        )
        self.create_timer(0.5, self._check_robot_feedback)
        self.precision_sensing_test = PrecisionSensingTestBridge(self)
        self.scanner_live = ScannerLiveBridge(self)
        # The driver publishes system_state at 125 Hz per arm; decoding every message cost the GUI ~28 % of a core
        # (operator 2026-11-29: GUI too slow). Its readers need <= 25 Hz (idle check 0.25 s fresh, DO confirmation 1 s,
        # control-box display), so take the serialized bytes and decode one message in SYSTEM_STATE_DECIMATION.
        for arm in ("right", "left"):
            self.joint_state_node.create_subscription(
                SystemState,
                f"/{arm}_rbpodo_hardware/system_state",
                self._system_state_raw_callback(arm),
                1,
                raw=True,
            )
        self.joint_state_node.create_subscription(
            JointState,
            "/joint_states",
            self._joint_state,
            10,
        )
        self.keyboard_input_node.create_subscription(
            UInt8,
            "/keyboard_teaching/arrow_state",
            self._keyboard_arrow_state,
            10,
        )
        self.keyboard_input_node.create_subscription(
            UInt8,
            "/keyboard_teaching/selection_key",
            self._keyboard_selection_key,
            10,
        )
        self.create_subscription(
            WideSensingResult,
            str(self.get_parameter("wide_sensing_result_topic").value),
            self._wide_sensing_result,
            10,
        )
        fastech_qos = QoSProfile(depth=1)
        fastech_qos.reliability = ReliabilityPolicy.RELIABLE
        fastech_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        # Own executor thread (as /joint_states): 2026-11-12 02:30 the shared GUI executor delivered a touch edge
        # 1.2 s late, after the start-touch search had already been sent.
        self.touch_input_node = spin_side_node("weld_action_gui_touch_input")
        self.touch_input_node.create_subscription(
            Bool,
            "/touch/contact",
            self._fastech_touch_contact,
            fastech_qos,
        )
        self.create_subscription(
            DigitalIoState,
            "/fastech/io_state",
            self._fastech_io_state,
            fastech_qos,
        )
        self.ui.post(
            self.ui.set_execution_configuration,
            self.get_parameter("expected_execute_motion").value,
            self.get_parameter("left_robot_ip").value,
            self.get_parameter("right_robot_ip").value,
            self.get_parameter("use_fake_head_hardware").value,
            self.get_parameter("hicomm_source_ip").value,
            self.get_parameter("hicomm_welder_ip").value,
            self.get_parameter("hicomm_port").value,
        )
        self.ui.post(
            self.ui.set_fastech_configuration,
            self.get_parameter("fastech_ip").value,
            self.get_parameter("fastech_board_id").value,
            self.get_parameter("fastech_poll_period_s").value,
        )

    def _keyboard_arrow_state(self, message):
        mask = int(message.data) & 0x0F
        key = KEYBOARD_ARROW_KEYS.get(mask)
        new_press = key is not None and mask != getattr(self, "_keyboard_last_mask", 0)
        # jog latency diagnosis: time of a new single-arrow press edge (consumed by set_keyboard_velocity)
        if new_press:
            self.keyboard_press_edge_monotonic = time.monotonic()
        self._keyboard_last_mask = mask
        # Latest physical state, so the Tk thread can tell a queued press
        # that was already released from one that is still held.
        self.keyboard_physical_key = key
        # Safety path stays entirely in the ROS executor: do not wait for the
        # Tk queue to notice a physical release before publishing velocity
        # zero. Multiple simultaneous arrows are also treated as STOP.
        if key is None:
            with self.keyboard_velocity_lock:
                moving = any(
                    abs(value) > 1e-12
                    for value in self.keyboard_velocity_command["values"]
                )
            if moving:
                self.clear_keyboard_velocity()
                self.get_logger().info(
                    "KEYBOARD PHYSICAL RELEASE · immediate ROS velocity zero"
                )
        else:
            # Lazy lookup also supports keyboard-only runtime test doubles.
            fast_press = getattr(self, "_keyboard_fast_press", None)
            if fast_press is not None:
                fast_press(key, new_press)
        # Do not coalesce physical edges: a short release between two presses
        # is precisely the safety event that must never be discarded.
        self.ui.post(
            self.ui.keyboard_arrow_state_received,
            mask,
        )

    def set_keyboard_fast_context(self, context):
        """Tk publishes the state its own key handler would check (or None)."""
        lock = getattr(self, "keyboard_fast_lock", None)
        if lock is None:
            return
        with lock:
            speed_override = getattr(self, "keyboard_speed_override", None)
            if speed_override is not None and context is not None:
                arm, speed, generation = speed_override
                if context.get("arm", arm) != arm or context.get("speed_generation", 0) >= generation:
                    self.keyboard_speed_override = None
                elif "linear_m_s" in context:
                    context = dict(context, linear_m_s=speed * 0.001)
            override = getattr(self, "keyboard_selection_override", None)
            if override is not None and context is not None and "selection" in context:
                if context["selection"] == override[0] or time.monotonic() - override[1] > 5.0:
                    self.keyboard_selection_override = None
                else:
                    context = dict(context, selection=override[0])
            self.keyboard_fast_context = context

    def _keyboard_selection_key(self, message):
        """Axis key: re-aim a held servo jog now, ahead of the Tk event loop."""
        if int(message.data) == ord("v"):
            self._keyboard_speed_key()
            return
        selection = KEYBOARD_SELECTION_KEYS.get(int(message.data))
        lock = getattr(self, "keyboard_fast_lock", None)
        if selection is None or lock is None:
            return
        with lock:
            context = self.keyboard_fast_context
            if (
                context is None or not context.get("armed")
                or time.monotonic() - context["updated_monotonic"] > KEYBOARD_FAST_REFRESH_MAX_AGE_S
            ):
                return
            self.keyboard_selection_override = (selection, time.monotonic())
            context = dict(context, selection=selection)
            self.keyboard_fast_context = context
        arm = context["arm"]
        key = self.keyboard_command_key_for(arm)
        # The native jog_robot_l backend stops on an axis change (Tk path).
        if key is None or self.keyboard_servo is None or key != getattr(self, "keyboard_physical_key", None):
            return
        try:
            velocity = self.resolve_keyboard_velocity(
                context["planning_group"], selection, key,
                context["linear_m_s"], context["angular_rad_s"], context["frame"],
            )
        except Exception:  # noqa: BLE001 - the Tk path reports TF/selection errors
            return
        self.set_keyboard_velocity(arm, velocity, key=key)

    def _keyboard_speed_key(self):
        """Apply a physical V press before Tk renders the selected speed."""
        with self.keyboard_fast_lock:
            context = self.keyboard_fast_context
            if (context is None or not context.get("armed")
                    or time.monotonic() - context["updated_monotonic"] > KEYBOARD_FAST_CONTEXT_MAX_AGE_S):
                return
            arm = context["arm"]
            if (self.active_motion_goal is not None or self.ui.sequence_running
                    or self.ui.keyboard_teaching_capture_in_progress or self.ui.keyboard_velocity_switching
                    or self.ui.keyboard_velocity_arm != arm):
                return
            speed = next_keyboard_speed(context["linear_m_s"] * 1000, KEYBOARD_LINEAR_SPEEDS_MM_S)
            generation = getattr(self, "keyboard_speed_generation", 0) + 1
            self.keyboard_speed_generation = generation
            self.keyboard_speed_override = (arm, speed, generation)
            self.keyboard_fast_context = dict(context, linear_m_s=speed * 0.001)
        self.clear_keyboard_velocity()
        self.ui.post_latest("keyboard_speed", self.ui.keyboard_speed_selected, arm, speed, generation)

    def _keyboard_fast_press(self, key, new_press):
        """Start or renew a physical-arrow jog in the ROS thread.

        The Tk path added its queue and event-loop delay (9-58 ms measured) to
        every jog start, and a busy GUI could let the deadman lapse while the
        key was still held.  Tk keeps every interlock: it publishes a context
        only it can evaluate (enabled, focus, selected arm/axis/frame/speed)
        and later adopts the running jog for its status and log.
        """
        lock = getattr(self, "keyboard_fast_lock", None)
        if lock is None:
            return
        with lock:
            context = self.keyboard_fast_context
        if context is None or not context.get("armed"):
            return
        age = time.monotonic() - context["updated_monotonic"]
        if age > KEYBOARD_FAST_REFRESH_MAX_AGE_S:
            return
        arm = context["arm"]
        ui = self.ui
        if (
            self.active_motion_goal is not None
            or getattr(ui, "sequence_running", True)
            or getattr(ui, "keyboard_teaching_capture_in_progress", True)
            or getattr(ui, "keyboard_velocity_switching", True)
            or getattr(ui, "keyboard_velocity_arm", None) != arm
        ):
            return
        if self.keyboard_command_key_for(arm) == key:
            # Held key: renew the deadman lease without a Tk round trip.
            self.refresh_keyboard_velocity(arm)
            return
        if not new_press or age > KEYBOARD_FAST_CONTEXT_MAX_AGE_S:
            # A key still held after a deliberate stop needs a new press; a
            # stale context leaves the start to the Tk path.
            return
        try:
            velocity = self.resolve_keyboard_velocity(
                context["planning_group"],
                context["selection"],
                key,
                context["linear_m_s"],
                context["angular_rad_s"],
                context["frame"],
            )
        except Exception:  # noqa: BLE001 - the Tk path reports TF/selection errors
            return
        self.set_keyboard_velocity(arm, velocity, key=key)

    def keyboard_command_key_for(self, arm):
        """Arrow that owns the current non-zero jog command of `arm`, else None."""
        token = self.keyboard_command_token(arm)
        return None if token is None else token[0]

    def keyboard_command_token(self, arm):
        """(arrow, generation) of the current non-zero jog command of `arm`, else None.

        Every set_keyboard_velocity() is a new generation, so the GUI can tell
        the command it already knows from a newer press of the same arrow.
        """
        with self.keyboard_velocity_lock:
            command = self.keyboard_velocity_command
            if command.get("arm") != arm or not any(
                abs(value) > 1e-12 for value in command.get("values", ())
            ):
                return None
            return (
                getattr(self, "keyboard_command_key", None),
                getattr(self, "keyboard_command_generation", 0),
            )

    def _wide_sensing_result(self, message):
        self.ui.post(
            self.ui.update_wide_sensing_result,
            copy.deepcopy(message),
        )

    def resolve_wide_sensing_segment(
        self,
        segment,
        source_frame,
        planning_group,
        offset_m,
        reverse,
    ):
        source_frame = str(source_frame).strip()
        if not source_frame:
            raise ValueError("Wide Sensing source frame is empty")
        if source_frame == "World":
            world_from_sensor = TransformStamped()
            world_from_sensor.header.frame_id = "World"
            world_from_sensor.child_frame_id = "World"
            world_from_sensor.transform.rotation.w = 1.0
        else:
            world_from_sensor = self.tf_buffer.lookup_transform(
                "World",
                source_frame,
                rclpy.time.Time(),
                timeout=Duration(seconds=1.0),
            )
        current_tcp = self._current_tcp_pose(planning_group)
        return wide_sensing_path_poses(
            segment.start,
            segment.end,
            world_from_sensor,
            current_tcp.orientation,
            offset_m=offset_m,
            reverse=reverse,
        )

    def resolve_keyboard_velocity(
        self,
        planning_group,
        selection,
        direction,
        linear_speed_m_s,
        angular_speed_rad_s,
        reference,
    ):
        # World-frame translation and all rotations do not need the current
        # TCP attitude.  Avoid a blocking TCP TF lookup on the common path.
        current = Pose()
        current.orientation.w = 1.0
        if str(reference).strip().lower() == "tool":
            transform = self.tf_buffer.lookup_transform(
                "World",
                tip_link_for_group(planning_group),
                rclpy.time.Time(),
                timeout=Duration(seconds=KEYBOARD_TF_LOOKUP_TIMEOUT_S),
            )
            current.orientation = transform.transform.rotation
        world_velocity = keyboard_velocity_vector(
            current.orientation,
            selection,
            direction,
            linear_speed_m_s,
            angular_speed_rad_s,
            reference,
        )
        arm = planning_group.removesuffix("_manipulator")
        base_frame = f"{arm}_manipulator_base_link"
        base_from_world = self.tf_buffer.lookup_transform(
            base_frame,
            "World",
            rclpy.time.Time(),
            timeout=Duration(seconds=KEYBOARD_TF_LOOKUP_TIMEOUT_S),
        )
        rotation = base_from_world.transform.rotation
        return (
            *_quaternion_rotate_vector(rotation, world_velocity[:3]),
            *_quaternion_rotate_vector(rotation, world_velocity[3:]),
        )

    def set_keyboard_velocity(self, arm, values, key=None):
        """Command a jog velocity; `key` is the physical arrow that holds it."""
        values = tuple(float(value) for value in values)
        if len(values) != 6 or not all(math.isfinite(value) for value in values):
            raise ValueError("keyboard velocity must contain six finite values")
        edge = getattr(self, "keyboard_press_edge_monotonic", None)
        latency_ms = None
        if edge is not None and any(abs(value) > 1e-12 for value in values):
            self.keyboard_press_edge_monotonic = None
            latency_ms = (time.monotonic() - edge) * 1000.0
        with self.keyboard_velocity_lock:
            self.keyboard_velocity_command = {
                "arm": arm,
                "values": values,
                "refreshed_monotonic": time.monotonic(),
                "deadman_timeout_s": KEYBOARD_VELOCITY_INITIAL_DEADMAN_TIMEOUT_S,
                "zero_burst_remaining": 0,
            }
            self.keyboard_command_key = key
            self.keyboard_command_generation = getattr(self, "keyboard_command_generation", 0) + 1
        # jog_robot_l is latched; publish once on start/direction/speed change.
        # Re-streaming identical non-zero messages can queue stale motion ahead
        # of the release zero when the subscriber is briefly delayed.
        if arm in self.keyboard_velocity_publishers:
            self._publish_keyboard_velocity(force=True)
        if latency_ms is not None:
            # Logged after the publish: logging (rcutils + /rosout) must not
            # delay the command it reports on.
            queue = getattr(getattr(self.ui, "_ui_queue", None), "qsize", lambda: -1)()
            log = self.get_logger().warning if latency_ms > 100.0 else self.get_logger().info
            log(f"KEYBOARD JOG LATENCY · arrow press -> velocity command {latency_ms:.0f} ms "
                f"(Tk queue {queue} items){' · GUI busy: check CPU / log spam' if latency_ms > 100.0 else ''}")

    def refresh_keyboard_velocity(self, arm):
        """Renew an active jog lease without changing its command."""
        with self.keyboard_velocity_lock:
            command = self.keyboard_velocity_command
            if command["arm"] != arm or not any(
                abs(value) > 1e-12 for value in command["values"]
            ):
                return False
            command["refreshed_monotonic"] = time.monotonic()
            command["deadman_timeout_s"] = KEYBOARD_VELOCITY_DEADMAN_TIMEOUT_S
            return True

    def clear_keyboard_velocity(self):
        with self.keyboard_velocity_lock:
            arm = self.keyboard_velocity_command["arm"]
            self.keyboard_velocity_command = {
                "arm": arm,
                "values": (0.0,) * 6,
                "refreshed_monotonic": time.monotonic(),
                "deadman_timeout_s": KEYBOARD_VELOCITY_INITIAL_DEADMAN_TIMEOUT_S,
                "zero_burst_remaining": KEYBOARD_ZERO_BURST_COUNT,
            }
            self.keyboard_command_key = None
        if arm in self.keyboard_velocity_publishers:
            self._publish_keyboard_velocity(force=True)

    def keyboard_teaching_uses_servo(self):
        return self.keyboard_servo is not None

    def keyboard_velocity_controller_ready(self, arm):
        if self.keyboard_servo is not None:
            return self.keyboard_servo.available(arm)
        return arm in self.keyboard_velocity_publishers

    def wait_until_keyboard_command_stopped(self, arm, timeout, stable_s=0.1):
        """Servo mode: the JTC reference, not RB's lagging motion, must stop."""
        return self.keyboard_servo.command_stopped(arm, timeout, stable_s)

    def restart_keyboard_servo(self, arm):
        """Servo-mode stop fallback; never RB move_stop while Servo-J streams."""
        return self.keyboard_servo.restart(arm)

    def _keyboard_servo_status(self, arm, code, text):
        message = f"{arm.upper()} keyboard Servo · {text}"
        if code in (0, 6):
            self.get_logger().info(message)
        else:
            self.get_logger().warning(message)
        self.ui.post(self.ui.log, message)

    def keyboard_velocity_feedback_ready(self, arm, maximum_age_s=0.25):
        received_at = self.last_robot_feedback_at.get(arm)
        if received_at is None or time.monotonic() - received_at > maximum_age_s:
            return False
        return CONTROLLED_JOINT_NAMES[arm].issubset(self.latest_joint_positions)

    def wait_for_keyboard_velocity_feedback(self, arm, timeout=1.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.keyboard_velocity_feedback_ready(arm):
                return True
            time.sleep(0.02)
        return False

    def _publish_keyboard_velocity(self, force=False):
        expired_arm = None
        # Read, decide and publish under one lock: the 50 Hz stream (ROS
        # thread) and a stop/start (Tk or ROS thread) must never publish a
        # stale non-zero twist after the newer zero.
        with self.keyboard_velocity_lock:
            arm = self.keyboard_velocity_command["arm"]
            values = tuple(self.keyboard_velocity_command["values"])
            refreshed = float(self.keyboard_velocity_command.get(
                "refreshed_monotonic", 0.0
            ))
            timeout_s = float(self.keyboard_velocity_command.get(
                "deadman_timeout_s", KEYBOARD_VELOCITY_DEADMAN_TIMEOUT_S
            ))
            if (
                arm in self.keyboard_velocity_publishers
                and any(abs(value) > 1e-12 for value in values)
                and time.monotonic() - refreshed
                > timeout_s
            ):
                values = (0.0,) * 6
                self.keyboard_velocity_command["values"] = values
                self.keyboard_velocity_command["refreshed_monotonic"] = time.monotonic()
                self.keyboard_velocity_command["zero_burst_remaining"] = (
                    KEYBOARD_ZERO_BURST_COUNT
                )
                self.keyboard_command_key = None
                expired_arm = arm
            zero_burst = int(self.keyboard_velocity_command.get(
                "zero_burst_remaining", 0
            ))
            if not any(abs(value) > 1e-12 for value in values) and zero_burst > 0:
                self.keyboard_velocity_command["zero_burst_remaining"] = zero_burst - 1
                publish_zero_burst = True
            else:
                publish_zero_burst = False
            if arm not in self.keyboard_velocity_publishers:
                return
            # Servo is not latched: it needs the twist every cycle while a key
            # is held and halts on its own when the stream stops.
            servo_streaming = self.keyboard_servo is not None and any(
                abs(value) > 1e-12 for value in values
            )
            if (
                not force
                and expired_arm is None
                and not publish_zero_burst
                and not servo_streaming
            ):
                return
            if self.keyboard_servo is not None:
                self.keyboard_servo.publish_twist(arm, values)
            else:
                message = Float64MultiArray()
                message.data = list(values)
                self.keyboard_velocity_publishers[arm].publish(message)
        if expired_arm is not None:
            self.get_logger().warning(
                f"{expired_arm.upper()} keyboard velocity deadman expired; "
                "published explicit zero"
            )
            self.ui.post(self.ui.keyboard_velocity_deadman_stopped, expired_arm)

    def _fastech_touch_contact(self, message):
        if not self.fastech_io_connected:
            return
        self.update_fastech_touch_input(message.data)
        # every sample (changes and the Fastech node's 0.5 s heartbeat): a state read after this time is current
        self.fastech_touch_input_at = time.monotonic()

    def _fastech_io_state(self, message):
        self.fastech_io_connected = bool(message.connected)
        if not message.connected:
            self.clear_fastech_touch_input()
        self.ui.post_latest(
            "fastech_io",
            self.ui.update_fastech_io,
            message,
        )

    @staticmethod
    def _call_service_sync(client, request, service_name, timeout=3.0):
        if not client.wait_for_service(timeout_sec=1.0):
            return False, f"ROS service unavailable: {service_name}"
        try:
            response = wait_for_future(
                client.call_async(request), timeout, service_name,
                timeout_message=f"ROS service timeout: {service_name}",
            )
            return bool(response.success), str(response.message)
        except Exception as error:
            return False, str(error)

    def set_fastech_output_sync(self, channel, enabled):
        if int(channel) == FASTECH_TOUCH_OUTPUT_PORT:
            request = SetBool.Request()
            request.data = bool(enabled)
            return self._call_service_sync(
                self.fastech_touch_enable_client,
                request,
                "/touch/enable",
            )
        request = FastechSetDigitalOutput.Request()
        request.channel = int(channel)
        request.value = bool(enabled)
        return self._call_service_sync(
            self.fastech_set_output_client,
            request,
            "/fastech/set_output",
        )

    def set_both_robot_power_sync(self, enable):
        """Send left and right arm-power requests before waiting for either."""
        pending = {}
        results = {}
        completed = threading.Event()
        result_lock = threading.Lock()
        for arm, client in self.robot_power_clients.items():
            service = f"/{arm}_rbpodo_hardware/set_robot_power"
            if not client.wait_for_service(timeout_sec=1.0):
                results[arm] = (False, f"ROS service unavailable: {service}")
                continue
            request = SetRobotPower.Request()
            request.enable = bool(enable)
            pending[arm] = client.call_async(request)
        if not pending:
            return results

        def response_ready(arm, future):
            try:
                response = future.result()
                value = (bool(response.success), str(response.message))
            except Exception as error:
                value = (False, str(error))
            with result_lock:
                results[arm] = value
                if all(name in results for name in pending):
                    completed.set()

        for arm, future in pending.items():
            future.add_done_callback(
                lambda done, selected=arm: response_ready(selected, done)
            )
        timeout = 35.0 if enable else 8.0
        if not completed.wait(timeout):
            for arm in pending:
                results.setdefault(arm, (False, "robot power service timeout"))
        return results

    def set_fastech_connection_sync(self, connect):
        client = (
            self.fastech_connect_client
            if connect
            else self.fastech_disconnect_client
        )
        service_name = "/fastech/connect" if connect else "/fastech/disconnect"
        return self._call_service_sync(
            client,
            Trigger.Request(),
            service_name,
            timeout=5.0,
        )

    def _system_state_raw_callback(self, arm, decimation=None):
        decimation = max(1, int(decimation or SYSTEM_STATE_DECIMATION))
        count = itertools.count()

        def callback(serialized):
            if next(count) % decimation:
                return
            self._system_state(deserialize_message(serialized, SystemState), arm)
        return callback

    def _system_state(self, message, arm):
        """Retain Rainbow controller I/O as a legacy monitor/test path."""
        self.latest_robot_motion_state[arm] = int(message.robot_state)
        self.last_motion_state_at[arm] = time.monotonic()
        self.legacy_node_touch_input_states[arm] = bool(
            message.digital_in[LEGACY_RAINBOW_TOUCH_INPUT_PORT]
        )
        self.legacy_node_digital_outputs[arm] = tuple(message.digital_out)
        if arm == "right":
            io_state = (tuple(message.digital_in), tuple(message.digital_out))
            if io_state != getattr(self, "_last_control_box_io", None):
                self._last_control_box_io = io_state
                self.ui.post_latest(
                    "right_control_box_io", self.ui.update_control_box_io, *io_state,
                )
        if not self.expect_robot_feedback[arm]:
            return
        self.last_robot_feedback_at[arm] = time.monotonic()
        self.robot_feedback_seen[arm] = True

    def update_fastech_touch_input(self, touch_active):
        """Consume the production Fastech touch edge from /touch/contact."""
        touch_active = bool(touch_active)
        probe = self.active_touch_probe
        guard = self.active_touch_guard
        arm = (
            probe[0]
            if probe is not None
            else guard[0]
            if guard is not None
            else "right"
        )
        previous_touch = self.fastech_touch_input_state
        self.fastech_touch_input_state = touch_active
        self.node_touch_input_states["left"] = touch_active
        self.node_touch_input_states["right"] = touch_active
        if (
            probe is not None
            and probe[0] == arm
            and previous_touch is False
            and touch_active
            and not self.touch_probe_stop_requested.is_set()
        ):
            # Latch before starting the worker.  Contact inputs can bounce
            # OFF/ON while the tool settles; only the first edge belongs to
            # this probe.
            self.touch_probe_stop_requested.set()
            try:
                # Latch the TCP at the Fastech DI0 edge. Waiting for measured
                # standstill before reading TF records braking overshoot as if
                # it were the physical contact point, especially along Y.
                self.touch_probe_edge_pose = self._current_tcp_pose(probe[2])
                self.ui.post(
                    self.ui.apply_touch_edge_capture,
                    copy.deepcopy(self.touch_probe_edge_pose),
                    probe[2],
                    probe[1],
                    copy.deepcopy(probe[3]),
                )
            except TransformException as error:
                self.touch_probe_edge_pose = None
                self.ui.post(
                    self.ui.log,
                    "Fastech DI0 edge TCP latch failed; stopped TCP will be "
                    f"used: {error}",
                )
            self.get_logger().warning(
                f"Fastech DI{FASTECH_TOUCH_INPUT_PORT} rising edge · {arm} · "
                f"stopping active probe {probe[1]}"
            )
            threading.Thread(
                target=self.stop_touch_probe_and_capture,
                daemon=True,
            ).start()
        if (
            guard is not None
            and guard[0] == arm
            and previous_touch is False
            and touch_active
            and not self.touch_guard_triggered.is_set()
        ):
            self.touch_guard_triggered.set()
            if self.touch_guard_use_joint_edge:
                # Save the last complete sample at DI0 receipt. FK runs only after the stop is confirmed.
                with self.measured_joint_snapshot_lock:
                    snapshot = self.measured_joint_snapshots.get(arm)
                self.touch_guard_joint_edge = (snapshot, time.monotonic(), self.get_clock().now().nanoseconds * 1e-9)
            else:
                # Latch the TCP at the edge (before braking) for existing touch measurements.
                try:
                    self.touch_guard_edge_pose = self._current_tcp_pose(f"{arm}_manipulator")
                except TransformException:
                    self.touch_guard_edge_pose = None
            threading.Thread(
                target=self.stop_touch_guarded_motion,
                daemon=True,
            ).start()
        if previous_touch is None or previous_touch != touch_active:
            self.ui.post(
                self.ui.update_touch_input,
                arm,
                touch_active,
            )

    def clear_fastech_touch_input(self):
        """Invalidate production touch state after Ethernet disconnect."""
        self.fastech_touch_input_state = None
        self.node_touch_input_states["left"] = None
        self.node_touch_input_states["right"] = None

    def _joint_state(self, message):
        """Use complete finite measured arm states as connection feedback."""
        positions = dict(zip(message.name, message.position))
        self.latest_joint_positions.update(
            {
                name: position
                for name, position in positions.items()
                if math.isfinite(position)
            }
        )
        received_at = time.monotonic()
        for arm, expected_names in CONTROLLED_JOINT_NAMES.items():
            if expected_names.issubset(positions) and all(
                math.isfinite(positions[name]) for name in expected_names
            ):
                self.last_robot_feedback_at[arm] = received_at
                self.last_measured_joints_at[arm] = received_at
                self.robot_feedback_seen[arm] = True
                snapshot = {
                    "positions": {name: float(positions[name]) for name in expected_names},
                    "received_monotonic": received_at,
                    "stamp_sec": (float(message.header.stamp.sec)
                                  + float(message.header.stamp.nanosec) * 1e-9),
                }
                with self.measured_joint_snapshot_lock:
                    self.measured_joint_snapshots[arm] = snapshot
                    history = (getattr(self, "measured_joint_history", None) or {}).get(arm)
                    if history is not None:
                        history.append((received_at, tuple(snapshot["positions"][name]
                                                           for name in sorted(expected_names))))
                record = getattr(self.ui, "record_weld_joint_sample", None)
                if record is not None:
                    record(arm, snapshot)

    def _display_trajectory_received(self, message):
        """Keep the latest non-empty trajectory displayed by MoveIt/RViz."""
        if not message.trajectory:
            return
        if not any(
            trajectory.joint_trajectory.points
            for trajectory in message.trajectory
        ):
            return
        self.latest_rviz_display = copy.deepcopy(message)
        self.latest_rviz_display_at = time.monotonic()

    def latest_rviz_plan(self):
        if self.latest_rviz_display is None:
            return None, None
        age = time.monotonic() - self.latest_rviz_display_at
        return copy.deepcopy(self.latest_rviz_display), age

    def capture_touch_pose(self, planning_group, source):
        try:
            pose = self._current_tcp_pose(planning_group)
        except TransformException as error:
            self.ui.post(
                self.ui.error,
                f"Touch TCP capture failed: {error}",
            )
            return
        self.ui.post(
            self.ui.apply_touch_capture,
            pose,
            planning_group,
            source,
        )

    def set_digital_output(self, port, value):
        """Legacy Rainbow controller output command used by its test panel."""
        if not self.legacy_digital_output_client.wait_for_service(timeout_sec=2.0):
            self.ui.post(
                self.ui.digital_output_result,
                port,
                False,
                "/right_rbpodo_hardware/set_digital_output unavailable",
            )
            return
        request = SetDigitalOutput.Request()
        request.port = port
        request.value = value
        future = self.legacy_digital_output_client.call_async(request)
        future.add_done_callback(
            lambda result: self._digital_output_result(result, port)
        )

    def _digital_output_result(self, future, port):
        try:
            response = future.result()
            self.ui.post(
                self.ui.digital_output_result,
                port,
                response.success,
                response.message,
            )
        except Exception as error:
            self.ui.post(
                self.ui.digital_output_result,
                port,
                False,
                str(error),
            )

    def _set_legacy_digital_output_sync(self, port, value):
        """Blocking Rainbow output command retained only for legacy use."""
        if not self.legacy_digital_output_client.wait_for_service(timeout_sec=2.0):
            return False, "RBPodo set_digital_output service unavailable"
        request = SetDigitalOutput.Request()
        request.port = int(port)
        request.value = bool(value)
        try:
            response = wait_for_future(
                self.legacy_digital_output_client.call_async(request), 3.0,
                "RBPodo digital output", timeout_message="RBPodo digital output command timed out",
            )
            success, message = response.success, response.message
        except Exception as error:
            return False, str(error)
        if not success:
            return False, message
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            outputs = self.legacy_node_digital_outputs.get("right")
            if outputs is not None and 0 <= int(port) < len(outputs):
                if bool(outputs[int(port)]) == bool(value):
                    return True, f"{message} · system_state confirmed"
            time.sleep(0.02)
        return False, (
            f"{message} · DO{int(port)} command accepted, but system_state "
            "confirmation timed out"
        )

    @staticmethod
    def _call_service_and_wait(client, request, description):
        if not client.wait_for_service(timeout_sec=2.0):
            return False, f"{description} service unavailable"
        try:
            response = wait_for_future(
                client.call_async(request), 10.0, description,
                timeout_message=f"{description} timed out",
            )
            return response.success, response.message
        except Exception as error:
            return False, str(error)

    def _send_action_goal_and_wait(
        self,
        client,
        goal,
        description,
        *,
        result_timeout=300.0,
        on_accepted=None,
        feedback_callback=None,
        track_active=True,
    ):
        """Submit an action goal and block only the calling worker thread."""
        sensing_test = getattr(self, "precision_sensing_test", None)
        if sensing_test is not None and sensing_test.busy:
            raise RuntimeError("A Hongik sensor scan is active; cancel/wait before another motion")
        hbeam = getattr(getattr(self, "ui", None), "hbeam_sensing_panel", None)
        if hbeam is not None and hbeam.blocks_motion(hbeam_motion_owner.get()):
            raise RuntimeError("The H-beam workflow is using the robot")
        def goal_ready(handle):
            if track_active:
                self.active_motion_goal = handle
            if on_accepted is not None:
                on_accepted(handle)

        call = ActionCall(description, on_accepted=goal_ready)
        # Lazy defaults also support worker-only runtime test doubles.
        lock = self.__dict__.setdefault("_motion_action_lock", threading.Lock())
        calls = self.__dict__.setdefault("_motion_action_calls", set())
        with lock:
            calls.add(call)
        try:
            if not client.wait_for_server(timeout_sec=3.0):
                raise RuntimeError(f"{description} action server unavailable")
            call.send(client, goal, feedback_callback)
            return call.wait(5.0, result_timeout)
        finally:
            with lock:
                calls.discard(call)
            if call.handle is self.active_motion_goal:
                self.active_motion_goal = None

    def motion_requests_active(self):
        with self._motion_action_lock:
            return self.active_motion_goal is not None or bool(self._motion_action_calls)

    def _check_robot_feedback(self):
        self._request_controller_states()
        feedback_timeout = max(
            1.0,
            float(self.get_parameter("robot_feedback_timeout").value),
        )
        move_group_ready = self.move_group_client.server_is_ready()
        for arm in ("left", "right", "head"):
            last_feedback = self.last_robot_feedback_at[arm]
            deadline = self.connection_deadline[arm]
            feedback_is_fresh = (
                last_feedback is not None
                and time.monotonic() - last_feedback <= feedback_timeout
            )
            velocity_mode_ready = (
                arm in self.keyboard_controller_states
                and self.keyboard_controller_states[arm] == "active"
            )
            controller_ready = (
                not self.execute_motion_enabled
                or velocity_mode_ready
                or (
                    self.controller_states[arm] == "active"
                    and self.joint_trajectory_clients[arm].server_is_ready()
                )
            )
            stack_ready = (
                self.robot_feedback_seen[arm]
                and feedback_is_fresh
                and (arm == "head" or move_group_ready)
                and controller_ready
            )
            if stack_ready and not self.robot_ready_reported[arm]:
                self.robot_ready_reported[arm] = True
                self.connection_deadline[arm] = None
                self.ui.post(self.ui.robot_feedback_connected, arm)
                continue
            if self.robot_ready_reported[arm] and not stack_ready:
                self.robot_ready_reported[arm] = False
                self.rviz_goal_refresh_pending = True
                detail = self._not_ready_detail(
                    arm,
                    feedback_is_fresh,
                    move_group_ready,
                    controller_ready,
                )
                self.ui.post(self.ui.robot_feedback_lost, arm, detail)
                self.get_logger().warning(
                    f"{arm.upper()} CONNECTION X · {detail}"
                )
                continue
            if (
                self.expect_robot_feedback[arm]
                and not self.robot_ready_reported[arm]
                and deadline is not None
                and time.monotonic() > deadline
            ):
                self.connection_deadline[arm] = None
                detail = (
                    "measured joint feedback received, but required controllers "
                    "did not become ready"
                    if self.robot_feedback_seen[arm]
                    else "no fresh complete measured joint state received"
                )
                self.ui.post(self.ui.robot_feedback_lost, arm)
                self.get_logger().error(
                    f"{arm.upper()} CONNECTION X · {detail}"
                )
                continue
            if (
                not self.expect_robot_feedback[arm]
                or not self.robot_feedback_seen[arm]
                or last_feedback is None
                or feedback_is_fresh
            ):
                continue
            self.robot_feedback_seen[arm] = False
            if self.robot_ready_reported[arm]:
                self.robot_ready_reported[arm] = False
                self.rviz_goal_refresh_pending = True
                self.ui.post(self.ui.robot_feedback_lost, arm)

        expected_real_arms = tuple(
            arm
            for arm in ("left", "right")
            if self.expect_robot_feedback[arm]
        )
        all_expected_arms_ready = (
            bool(expected_real_arms)
            and move_group_ready
            and all(
                self.robot_ready_reported[arm]
                for arm in expected_real_arms
            )
        )
        if (
            self.rviz_goal_refresh_pending
            and all_expected_arms_ready
            and self.rviz_goal_refresh_publisher.get_subscription_count() > 0
        ):
            # This invokes RViz's own "Goal State = <current>" callback. It
            # changes only the orange query state and sends no robot command.
            self.rviz_goal_refresh_publisher.publish(Empty())
            self.rviz_goal_refresh_pending = False
            self.get_logger().info(
                "Requested RViz Goal State refresh from current state"
            )

    def _request_controller_states(self):
        if not self.controller_list_client.service_is_ready():
            return
        if (
            self.controller_state_future is not None
            and not self.controller_state_future.done()
        ):
            return
        self.controller_state_future = self.controller_list_client.call_async(
            ListControllers.Request()
        )
        self.controller_state_future.add_done_callback(
            self._controller_states_received
        )

    def _controller_states_received(self, future):
        try:
            response = future.result()
        except Exception as error:
            self.get_logger().warning(
                f"Failed to read controller states: {error}"
            )
            return
        states = {
            controller.name: controller.state
            for controller in response.controller
        }
        for arm, name in CONTROLLER_NAMES.items():
            self.controller_states[arm] = states.get(name)
        for arm, name in KEYBOARD_VELOCITY_CONTROLLER_NAMES.items():
            self.keyboard_controller_states[arm] = states.get(name)

    def _not_ready_detail(
        self,
        arm,
        feedback_is_fresh,
        move_group_ready,
        controller_ready,
    ):
        if not feedback_is_fresh:
            return "measured joint feedback timeout"
        if arm != "head" and not move_group_ready:
            return "MoveGroup action unavailable"
        if (
            arm in self.keyboard_controller_states
            and self.keyboard_controller_states[arm] == "active"
        ):
            return "stack not ready while Cartesian velocity controller is active"
        if self.controller_states[arm] != "active":
            return (
                f"{CONTROLLER_NAMES[arm]} state="
                f"{self.controller_states[arm] or 'unknown'}"
            )
        if not controller_ready:
            return "FollowJointTrajectory action unavailable"
        return "stack not ready"

    def _current_tcp_transform(self, planning_group):
        return self.tf_buffer.lookup_transform(
            "World",
            tip_link_for_group(planning_group),
            rclpy.time.Time(),
            timeout=Duration(seconds=1.0),
        )

    def _path_start_tcp_pose(self, planning_group, timeout=1.0):
        """TCP for the start of a new path: FK of joints measured *after* now.

        A path that starts from a stale TCP makes the planner move the arm
        back to it first (6-18 mm against the previous move in cleaner
        sequences).  Falls back to TF if no fresh joint state arrives.
        """
        arm = planning_group.removesuffix("_manipulator")
        requested = self.get_clock().now().nanoseconds * 1e-9
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self.measured_joint_snapshot_lock:
                snapshot = copy.deepcopy(self.measured_joint_snapshots.get(arm))
            if snapshot is not None and snapshot["stamp_sec"] >= requested:
                names = sorted(snapshot["positions"])
                try:
                    return self._fk_pose_for_joints(
                        planning_group, names,
                        [snapshot["positions"][name] for name in names],
                    )
                except RuntimeError as error:
                    self.get_logger().warning(f"Path start FK failed, using TF: {error}")
                    break
            time.sleep(0.005)
        else:
            self.get_logger().warning(
                f"No fresh {arm} joint state for path start within {timeout:.1f} s; using TF"
            )
        return self._current_tcp_pose(planning_group)

    def _current_tcp_pose(self, planning_group):
        transform = self._current_tcp_transform(planning_group)
        source = transform.transform
        pose = Pose()
        pose.position.x = source.translation.x
        pose.position.y = source.translation.y
        pose.position.z = source.translation.z
        pose.orientation = source.rotation
        return pose

    def resolve_tcp_joint_state(
        self,
        planning_group,
        target_pose,
        expected_joint_names,
        endpoint,
        teaching_name,
        seed_positions=None,
        task_position=None,
        plate_joint_path=False,
    ):
        """Use MoveIt IK to make a named pose's joints match its corrected TCP.
        seed_positions: start IK from these joints and refuse a solution on another arm branch
        (IK_SEED_MAX_JUMP_RAD per joint); when that fails, retry from the robot's current joints (same check)."""
        if not rclpy.ok():
            return
        task_context = () if task_position is None else (task_position,)
        if not self.ik_client.wait_for_service(timeout_sec=2.0):
            self.ui.post(self.ui.corrected_tcp_joint_state_failed, endpoint, teaching_name,
                         "/compute_ik unavailable", *task_context)
            return False
        attempts = [None] if seed_positions is None else [("stored joints", tuple(seed_positions))]
        if seed_positions is not None:
            current = getattr(self, "latest_joint_positions", {}) or {}
            if all(name in current for name in expected_joint_names):
                attempts.append(("current joints", tuple(current[name] for name in expected_joint_names)))
        if plate_joint_path:
            # Use this arm configuration as the datum, including whole turns.
            if len(attempts) != 2:
                self.ui.post(self.ui.corrected_tcp_joint_state_failed, endpoint, teaching_name,
                             "평판 IK에 필요한 현재 오른팔 관절값 없음",
                             *((task_position,) if task_position is not None else ()))
                return False
            attempts.reverse()
            anchor = attempts[0][1]
        errors = []
        for attempt in attempts:
            resolved, error = self._solve_tcp_ik(
                planning_group, target_pose, expected_joint_names,
                None if attempt is None else attempt[1],
            )
            if resolved is None and error is None:        # shutdown
                return
            if resolved is not None and plate_joint_path:
                from construct_robot.core.plate_motion import check_plate_joint_path

                for name, angle in zip(expected_joint_names, anchor):
                    resolved[name] = nearest_joint_turn(resolved[name], angle)
                try:
                    check_plate_joint_path(expected_joint_names, (anchor, [resolved[n] for n in expected_joint_names]))
                except ValueError as failure:
                    resolved, error = None, str(failure)
            if resolved is not None:
                self.ui.post(
                    self.ui.apply_corrected_tcp_joint_state,
                    endpoint,
                    teaching_name,
                    planning_group,
                    tuple(expected_joint_names),
                    tuple(resolved[name] for name in expected_joint_names),
                    copy.deepcopy(target_pose),
                    *task_context,
                )
                return True
            errors.append(error if attempt is None else f"from {attempt[0]}: {error}")
        self.ui.post(
            self.ui.corrected_tcp_joint_state_failed,
            endpoint,
            teaching_name,
            " · ".join(errors),
            *task_context,
        )

    def _solve_tcp_ik(self, planning_group, target_pose, expected_joint_names, seed, avoid_collisions=False):
        """One /compute_ik call -> (resolved {name: q}, None) or (None, reason); (None, None) on shutdown.
        avoid_collisions: only collision-free solutions (the H-beam pivot pre-check: the torch cable model)."""
        request = GetPositionIK.Request()
        request.ik_request.group_name = planning_group
        request.ik_request.robot_state.is_diff = True
        if seed is not None:
            request.ik_request.robot_state.joint_state.name = list(expected_joint_names)
            request.ik_request.robot_state.joint_state.position = [float(v) for v in seed]
        request.ik_request.ik_link_name = tip_link_for_group(planning_group)
        request.ik_request.pose_stamped.header.frame_id = "World"
        request.ik_request.pose_stamped.header.stamp = (
            self.get_clock().now().to_msg()
        )
        request.ik_request.pose_stamped.pose = copy.deepcopy(target_pose)
        # This call resolves and persists a kinematic seed only.  A sensed weld
        # point is intentionally on the workpiece and can be rejected as a
        # collision if scene geometry is present.  Actual Plan/Execute still
        # performs normal collision checking before any physical movement.
        request.ik_request.avoid_collisions = bool(avoid_collisions)
        request.ik_request.timeout = Duration(seconds=3.0).to_msg()
        try:
            response = wait_for_future(self.ik_client.call_async(request), 4.0, "/compute_ik")
        except Exception as error:
            return (None, str(error)) if rclpy.ok() else (None, None)
        if response.error_code.val != 1:
            return None, f"MoveIt IK error code {response.error_code.val}"
        resolved = dict(zip(
            response.solution.joint_state.name,
            response.solution.joint_state.position,
        ))
        missing = [name for name in expected_joint_names if name not in resolved]
        if missing:
            return None, "corrected TCP IK omitted joints: " + ", ".join(missing)
        if seed is not None:
            for name, value in zip(expected_joint_names, seed):
                resolved[name] = nearest_joint_turn(resolved[name], float(value))
            for index, (name, value) in enumerate(zip(expected_joint_names, seed)):
                jump = abs(resolved[name] - float(value))
                if jump > IK_SEED_MAX_JUMP_RAD[min(index, len(IK_SEED_MAX_JUMP_RAD) - 1)]:
                    return None, (f"IK solution is on another arm branch ({name} moves "
                                  f"{math.degrees(jump):.0f} deg from the seed)")
        return resolved, None

    def resolve_tcp_joint_states(self, targets, *, task_position=None, on_finished=None):
        """Resolve related corrected named poses serially for deterministic YAML."""
        succeeded = True
        for (
            endpoint,
            planning_group,
            target_pose,
            joint_names,
            teaching_name,
            *seed,
        ) in targets:
            ok = self.resolve_tcp_joint_state(
                planning_group,
                target_pose,
                joint_names,
                endpoint,
                teaching_name,
                seed[0] if seed else None,
                task_position=task_position,
                **({"plate_joint_path": True} if len(seed) > 1 and seed[1] else {}),
            )
            succeeded = bool(ok) and succeeded
        if on_finished is not None:
            # FIFO UI queue: completion follows all applied/saved joint states.
            self.ui.post(on_finished, succeeded)

    def publish_points(self, points, visible=True):
        displayed_points = points if visible else []
        markers, pose_array = make_weld_visualization(
            displayed_points,
            "World",
            self.get_clock().now().to_msg(),
        )
        self.marker_publisher.publish(markers)
        self.pose_publisher.publish(pose_array)

    def publish_seam_comparison(self, raw_points, corrected_points, visible=True):
        """Show raw seam opaque and offset-corrected seam translucent."""
        stamp = self.get_clock().now().to_msg()
        markers = MarkerArray()
        delete = Marker()
        delete.action = Marker.DELETEALL
        markers.markers.append(delete)
        if visible:
            for marker_id, points, color in (
                (100, raw_points, (1.0, 0.05, 0.02, 1.0)),
                (101, corrected_points, (0.0, 0.7, 1.0, 0.38)),
            ):
                line = Marker()
                line.header.frame_id = "World"
                line.header.stamp = stamp
                # moveit.rviz already enables this namespace.
                line.ns = "weld_seam"
                line.id = marker_id
                line.type = Marker.LINE_STRIP
                line.action = Marker.ADD
                line.scale.x = 0.006 if marker_id == 100 else 0.010
                line.color.r, line.color.g, line.color.b, line.color.a = color
                line.points = [
                    Point(
                        x=pose.position.x,
                        y=pose.position.y,
                        z=pose.position.z,
                    )
                    for pose in points
                ]
                markers.markers.append(line)
        self.marker_publisher.publish(markers)
        pose_array = PoseArray()
        pose_array.header.frame_id = "World"
        pose_array.header.stamp = stamp
        pose_array.poses = list(raw_points)
        self.pose_publisher.publish(pose_array)

    def publish_touch_geometry(self, endpoint, wall, floor, seam_point):
        """Show two Fastech DI0 contacts, their midpoint, and reconstructed seam point."""
        endpoint = str(endpoint).strip().lower()
        if endpoint not in ("start", "goal"):
            raise ValueError(f"unknown touch endpoint: {endpoint}")
        if not all(pose_is_valid(pose) for pose in (wall, floor, seam_point)):
            raise ValueError("touch visualization poses must be valid")
        midpoint = midpoint_pose(wall, floor)
        stamp = self.get_clock().now().to_msg()
        markers = MarkerArray()
        base_id = 300 if endpoint == "start" else 400
        namespace = "seam_touch_geometry"

        # Delete only this endpoint's old diagnostic markers so the weld path
        # and the other endpoint remain visible.
        for marker_id in range(base_id, base_id + 16):
            marker = Marker()
            marker.header.frame_id = "World"
            marker.header.stamp = stamp
            marker.ns = namespace
            marker.id = marker_id
            marker.action = Marker.DELETE
            markers.markers.append(marker)

        items = (
            ("WALL TOUCH", wall, (1.0, 0.08, 0.05, 1.0)),
            ("FLOOR TOUCH", floor, (0.05, 0.3, 1.0, 1.0)),
            ("SEAM POINT", seam_point, (0.0, 1.0, 0.2, 1.0)),
            ("1:1 MIDPOINT", midpoint, (1.0, 0.8, 0.0, 1.0)),
        )
        for index, (label_text, pose, color) in enumerate(items):
            sphere = Marker()
            sphere.header.frame_id = "World"
            sphere.header.stamp = stamp
            sphere.ns = namespace
            sphere.id = base_id + index * 2
            sphere.type = Marker.SPHERE
            sphere.action = Marker.ADD
            sphere.pose = copy.deepcopy(pose)
            sphere.scale.x = sphere.scale.y = sphere.scale.z = 0.014
            (
                sphere.color.r,
                sphere.color.g,
                sphere.color.b,
                sphere.color.a,
            ) = color
            markers.markers.append(sphere)

            label = Marker()
            label.header.frame_id = "World"
            label.header.stamp = stamp
            label.ns = namespace
            label.id = base_id + index * 2 + 1
            label.type = Marker.TEXT_VIEW_FACING
            label.action = Marker.ADD
            label.pose.position.x = pose.position.x
            label.pose.position.y = pose.position.y
            label.pose.position.z = pose.position.z + 0.022
            label.pose.orientation.w = 1.0
            label.scale.z = 0.018
            label.color.r = label.color.g = label.color.b = 1.0
            label.color.a = 1.0
            label.text = f"{endpoint.upper()} {label_text}"
            markers.markers.append(label)

        connection = Marker()
        connection.header.frame_id = "World"
        connection.header.stamp = stamp
        connection.ns = namespace
        connection.id = base_id + 12
        connection.type = Marker.LINE_STRIP
        connection.action = Marker.ADD
        connection.scale.x = 0.003
        connection.color.r = connection.color.g = connection.color.b = 0.9
        connection.color.a = 0.8
        connection.points = [
            Point(x=wall.position.x, y=wall.position.y, z=wall.position.z),
            Point(
                x=midpoint.position.x,
                y=midpoint.position.y,
                z=midpoint.position.z,
            ),
            Point(x=floor.position.x, y=floor.position.y, z=floor.position.z),
        ]
        markers.markers.append(connection)
        self.marker_publisher.publish(markers)

    def acquire_points(
        self,
        reference,
        axis,
        distance,
        count,
        explicit_position,
        rpy_offset,
        rpy_reference,
        visible,
        planning_group,
    ):
        try:
            tcp = self._current_tcp_pose(planning_group)
            if explicit_position is not None:
                (
                    tcp.position.x,
                    tcp.position.y,
                    tcp.position.z,
                ) = explicit_position
            tcp = pose_with_rpy_offset(
                tcp, *rpy_offset, reference=rpy_reference
            )
            points = straight_waypoints(
                tcp,
                distance,
                count,
                axis,
                reference,
            )
        except (TransformException, ValueError) as error:
            self.ui.post(
                self.ui.error,
                f"Straight path acquisition failed: {error}",
            )
            return
        self.publish_points(points, visible)
        self.ui.post(self.ui.set_new_points, points, "straight")
        start_description = (
            "current TCP"
            if explicit_position is None
            else (
                "World XYZ "
                f"({explicit_position[0]:.3f}, "
                f"{explicit_position[1]:.3f}, "
                f"{explicit_position[2]:.3f})"
            )
        )
        self.ui.post(
            self.ui.log,
            f"Acquired straight seam · start={start_description} · "
            f"{reference} {axis.upper()} · "
            f"distance={distance * 1000.0:.1f} mm · {count} poses",
        )

    def generate_circle(
        self,
        normal_axis,
        radius,
        count,
        closed,
        face_center,
        visible,
        planning_group,
    ):
        try:
            tcp = self._current_tcp_pose(planning_group)
            points = circle_waypoints(
                tcp,
                radius,
                count,
                closed,
                face_center,
                normal_axis,
            )
        except (TransformException, ValueError) as error:
            self.ui.post(self.ui.error, f"Circle generation failed: {error}")
            return
        self.publish_points(points, visible)
        self.ui.post(self.ui.set_new_points, points, "circle")
        description = (
            f"{count} unique points"
            f"{' + closing point' if closed else ''}, radius={radius:.3f} m"
        )
        orientation = (
            "TCP +Z faces center"
            if face_center
            else "fixed TCP orientation"
        )
        self.ui.post(
            self.ui.log,
            f"Generated World-{normal_axis.upper()} normal circle · "
            f"{description} · {orientation}",
        )

    def capture_initial_state(self, planning_group, pose_name="robot_start"):
        try:
            joint_names, positions, tcp, provenance = self.capture_measured_teaching_snapshot(
                planning_group, pose_name)
        except (RuntimeError, ValueError, TransformException) as error:
            self.ui.post(self.ui.error, f"Teaching capture rejected: {error}")
            return
        self.ui.post(
            self.ui.apply_initial_state,
            pose_name,
            planning_group,
            joint_names,
            positions,
            tcp,
            True,
            provenance,
        )

    def _fk_pose_for_joints(self, planning_group, joint_names, positions, *, tip_link=None):
        if not self.fk_client.wait_for_service(timeout_sec=1.0):
            raise RuntimeError("/compute_fk unavailable")
        request = GetPositionFK.Request()
        request.header.frame_id = "World"
        request.fk_link_names = [tip_link or tip_link_for_group(planning_group)]
        request.robot_state.is_diff = True
        request.robot_state.joint_state.name = list(joint_names)
        request.robot_state.joint_state.position = [float(value) for value in positions]
        finished = threading.Event()
        outcome = {}

        def done(future):
            try:
                outcome["response"] = future.result()
            except Exception as error:
                outcome["error"] = error
            finished.set()

        self.fk_client.call_async(request).add_done_callback(done)
        if not finished.wait(timeout=3.0):
            raise RuntimeError("/compute_fk timed out")
        if "error" in outcome:
            raise RuntimeError(f"/compute_fk failed: {outcome['error']}")
        response = outcome["response"]
        if response.error_code.val != 1 or not response.pose_stamped:
            raise RuntimeError(f"/compute_fk returned code {response.error_code.val}")
        pose = response.pose_stamped[0]
        if pose.header.frame_id != "World":
            raise RuntimeError(f"FK frame {pose.header.frame_id} is not World")
        return copy.deepcopy(pose.pose)

    def validate_named_pose_recall(self, pose_name, planning_group,
                                   joint_names, positions, saved_tcp):
        """Reject legacy/stale q/TCP pairs before any named-pose planning."""
        if not pose_is_valid(saved_tcp):
            raise ValueError("saved TCP pose is unavailable")
        arm = planning_group.removesuffix("_manipulator")
        if set(joint_names) != ARM_JOINT_NAMES[arm] or len(joint_names) != 6:
            raise ValueError("saved six-joint state is incomplete")
        fk_tcp = self._fk_pose_for_joints(planning_group, joint_names, positions)
        position_error_mm = math.dist(
            _pose_position_tuple(saved_tcp), _pose_position_tuple(fk_tcp))*1000.0
        orientation_error_deg = math.degrees(quaternion_angular_distance(
            saved_tcp.orientation, fk_tcp.orientation))
        with self.measured_joint_snapshot_lock:
            current = copy.deepcopy(self.measured_joint_snapshots.get(arm))
        current_q = ([current["positions"].get(name) for name in joint_names]
                     if current else None)
        try:
            current_tcp = self._current_tcp_pose(planning_group)
            current_tcp_values = self.ui._pose_values(current_tcp)
        except TransformException:
            current_tcp_values = "N/A"
        mode = "CARTESIAN" if pose_name in TCP_POSE_TEACHING_POSES else "JOINT"
        self.get_logger().info(
            f"NAMED POSE RECALL · pose_name={pose_name} · execution_mode={mode} · "
            f"current_q={current_q} · saved_q={list(positions)} · "
            f"current_tcp_tf={current_tcp_values} · "
            f"saved_tcp={self.ui._pose_values(saved_tcp)} · "
            f"fk_saved_q={self.ui._pose_values(fk_tcp)} · "
            f"saved_tcp_vs_fk_saved_q_error_mm={position_error_mm:.2f} · "
            f"orientation_error_deg={orientation_error_deg:.2f}")
        if (position_error_mm > float(self.get_parameter("teaching_fk_tf_position_tolerance_mm").value)
                or orientation_error_deg > float(self.get_parameter("teaching_fk_tf_orientation_tolerance_deg").value)):
            raise ValueError(
                f"{pose_name} saved TCP/FK mismatch {position_error_mm:.2f} mm / "
                f"{orientation_error_deg:.2f} deg; re-teach this pose")
        return fk_tcp

    def publish_wire_tip_tf(self, tip_tcp_m, arm="right"):
        """Static TF <arm>_manipulator_ee_point -> <arm>_wire_tip at the calibrated wire tip (RViz; TCP-frame
        vector [m], identity rotation). None publishes nothing."""
        if tip_tcp_m is None:
            return False
        from geometry_msgs.msg import TransformStamped
        from tf2_ros import StaticTransformBroadcaster
        if getattr(self, "_wire_tip_tf", None) is None:
            self._wire_tip_tf = StaticTransformBroadcaster(self)
        message = TransformStamped()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = f"{arm}_manipulator_ee_point"
        message.child_frame_id = f"{arm}_wire_tip"
        message.transform.translation.x, message.transform.translation.y, message.transform.translation.z = (
            float(v) for v in tip_tcp_m)
        message.transform.rotation.w = 1.0
        self._wire_tip_tf.sendTransform(message)
        return True

    WIRE_DIAMETER_M = 0.0012

    def publish_wire_model(self, stickout_m, arm="right", *, pivot_tcp_m=None):
        """Draw the nominal wire and the rotation centre dot in the TCP frame [m]."""
        length = float(stickout_m)
        if not math.isfinite(length) or not 0.0 < length < 0.2:
            return False
        endpoint = np.asarray((0., 0., length) if pivot_tcp_m is None else pivot_tcp_m, dtype=float)
        if endpoint.shape != (3,) or not np.isfinite(endpoint).all():
            return False
        if getattr(self, "_wire_model_publisher", None) is None:
            self._wire_model_publisher = self.create_publisher(
                MarkerArray, "wire_tip_markers", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        stamp = self.get_clock().now().to_msg()
        wire, tip = Marker(), Marker()
        for marker_id, marker in enumerate((wire, tip)):
            marker.header.frame_id = f"{arm}_manipulator_ee_point"
            marker.header.stamp = stamp
            marker.ns = f"{arm}_welding_wire"
            marker.id = marker_id
            marker.action = Marker.ADD
            marker.frame_locked = True
            marker.pose.orientation.w = 1.0
        wire.type = Marker.CYLINDER
        wire.pose.position.z = 0.5 * length
        wire.scale.x = wire.scale.y = self.WIRE_DIAMETER_M
        wire.scale.z = length
        wire.color.r = wire.color.g = wire.color.b = 0.65
        wire.color.a = 1.0
        tip.type = Marker.SPHERE                         # the rotation centre, a little wider than the wire
        tip.pose.position.x, tip.pose.position.y, tip.pose.position.z = map(float, endpoint)
        tip.scale.x = tip.scale.y = tip.scale.z = 0.002
        tip.color.r, tip.color.g, tip.color.b, tip.color.a = 1.0, 0.45, 0.0, 1.0
        markers = MarkerArray()
        markers.markers = [wire, tip]
        self._wire_model_publisher.publish(markers)
        return True

    def capture_measured_teaching_snapshot(self, planning_group, pose_name):
        """One post-standstill joint sample is the sole canonical pose source."""
        arm = planning_group.removesuffix("_manipulator")
        joint_names = tuple(f"{arm}_manipulator_joint{i}" for i in range(1, 7))
        with self.keyboard_velocity_lock:
            keyboard_arm = self.keyboard_velocity_command["arm"]
        if keyboard_arm == arm:
            self.clear_keyboard_velocity()
        if not self.wait_until_arm_stopped(arm, timeout=2.5):
            raise RuntimeError("arm did not reach measured standstill")
        standstill_at = time.monotonic()
        deadline = standstill_at + 1.0
        snapshot = None
        while time.monotonic() < deadline:
            with self.measured_joint_snapshot_lock:
                candidate = copy.deepcopy(self.measured_joint_snapshots.get(arm))
            if candidate and candidate["received_monotonic"] > standstill_at:
                snapshot = candidate
                break
            time.sleep(0.01)
        if snapshot is None:
            raise RuntimeError("no new complete six-joint sample after standstill")
        age_ms = (time.monotonic()-snapshot["received_monotonic"])*1000.0
        if age_ms > float(self.get_parameter("teaching_joint_state_max_age_ms").value):
            raise RuntimeError(f"measured joint state is stale ({age_ms:.1f} ms)")
        positions = tuple(snapshot["positions"][name] for name in joint_names)
        fk_tcp = self._fk_pose_for_joints(planning_group, joint_names, positions)
        observed = self._current_tcp_transform(planning_group)
        tf_tcp = Pose()
        tf_tcp.position.x = observed.transform.translation.x
        tf_tcp.position.y = observed.transform.translation.y
        tf_tcp.position.z = observed.transform.translation.z
        tf_tcp.orientation = observed.transform.rotation
        tf_stamp_s = (float(observed.header.stamp.sec)
                      + float(observed.header.stamp.nanosec)*1e-9)
        tf_age_ms = (self.get_clock().now().nanoseconds*1e-9-tf_stamp_s)*1000.0
        position_error_mm = math.dist(
            _pose_position_tuple(fk_tcp), _pose_position_tuple(tf_tcp))*1000.0
        orientation_error_deg = math.degrees(quaternion_angular_distance(
            fk_tcp.orientation, tf_tcp.orientation))
        self.get_logger().info(
            f"TEACH CAPTURE · {pose_name} · q_measured={list(positions)} rad · "
            f"FK TCP={self.ui._pose_values(fk_tcp)} · "
            f"TF TCP={self.ui._pose_values(tf_tcp)} · "
            f"FK/TF error={position_error_mm:.2f} mm / "
            f"{orientation_error_deg:.2f} deg · joint_state_age_ms={age_ms:.1f} · "
            f"tf_age_ms={tf_age_ms:.1f}")
        if (position_error_mm > float(self.get_parameter("teaching_fk_tf_position_tolerance_mm").value)
                or orientation_error_deg > float(self.get_parameter("teaching_fk_tf_orientation_tolerance_deg").value)):
            raise RuntimeError(f"FK/TF mismatch = {position_error_mm:.2f} mm / {orientation_error_deg:.2f} deg")
        tf_max_age_ms = float(
            self.get_parameter("teaching_tf_max_age_ms").value
        )
        tf_fresh = tf_age_ms <= tf_max_age_ms
        if not tf_fresh:
            # FK from the fresh, complete six-joint snapshot is the canonical
            # saved TCP.  robot_state_publisher may publish the matching TF at
            # a lower cadence; once FK/TF geometry agrees above, timestamp age
            # alone must not silently keep an older WAIT teaching active.
            self.get_logger().warning(
                f"TEACH CAPTURE · {pose_name} · TF timestamp is stale "
                f"({tf_age_ms:.1f} ms), accepted because fresh-joint FK and "
                "observed TF agree"
            )
        provenance = {
            "capture_source": "measured_joint_fk",
            "tcp_source": "moveit_fk",
            "joint_state_timestamp": snapshot["stamp_sec"],
            "joint_state_age_ms": age_ms,
            "tf_age_ms": tf_age_ms,
            "tf_fresh": tf_fresh,
            "tf_fk_position_error_mm": position_error_mm,
            "tf_fk_orientation_error_deg": orientation_error_deg,
        }
        self.get_logger().info(f"TEACH CAPTURE · {pose_name} · SAVE=ACCEPTED")
        return joint_names, positions, fk_tcp, provenance

    def execute_touch_probe(
        self,
        planning_group,
        probe_kind,
        direction,
        distance,
        velocity_scale,
        interpolation_step,
    ):
        """Execute a straight World-vector probe path; the GUI cancels on Fastech DI0."""
        arm = planning_group.removesuffix("_manipulator")
        try:
            start = self._path_start_tcp_pose(planning_group)
            self.touch_probe_cancel_event.set()
            self.touch_probe_cancel_event = threading.Event()
            self.active_touch_probe = (
                arm,
                probe_kind,
                planning_group,
                copy.deepcopy(start),
                velocity_scale,
                interpolation_step,
            )
            self.touch_probe_edge_pose = None
            self.touch_probe_controller_deactivated = False
            self.touch_probe_stop_requested.clear()
            # MoveIt's GetCartesianPath already interpolates this segment using
            # max_step.  Supplying every 1 mm point here duplicated that work
            # and made a 50 mm probe spend many seconds in PLAN PREVIEW.
            count = 2
            if isinstance(direction, str):
                points = straight_waypoints(
                    start, distance, count, direction.lower(), "world"
                )
            else:
                dx, dy, dz = _unit_vector(direction, "touch probe direction")
                goal = copy.deepcopy(start)
                goal.position.x += float(distance) * dx
                goal.position.y += float(distance) * dy
                goal.position.z += float(distance) * dz
                points = [copy.deepcopy(start), goal]
        except (TransformException, ValueError) as error:
            self.active_touch_probe = None
            self.ui.post(self.ui.touch_probe_failed, str(error))
            return
        self.publish_points(points, True)
        self.submit_cartesian_motion(
            points,
            velocity_scale,
            interpolation_step,
            True,
            True,
            False,
            planning_group,
        )

    def stop_touch_probe_and_capture(self):
        """Stop command streaming, confirm standstill, then capture TCP."""
        if not self.touch_stop_lock.acquire(blocking=False):
            return
        try:
            self._stop_touch_probe_and_capture_locked()
        finally:
            self.touch_stop_lock.release()

    def _stop_touch_probe_and_capture_locked(self):
        """Serialized implementation for a Fastech DI0 rising edge."""
        probe = self.active_touch_probe
        if probe is None:
            return
        arm, kind, planning_group, start, speed, interpolation = probe
        cancel_event = self.touch_probe_cancel_event
        stationary, controller_deactivated = self._stop_motion_on_touch(
            arm, f"probe {kind}"
        )
        self.touch_probe_controller_deactivated = controller_deactivated
        if not stationary:
            self.active_touch_probe = None
            self.ui.post(
                self.ui.touch_probe_failed,
                "Touch stop not confirmed; automatic controller restore/retract inhibited",
            )
            return
        try:
            stopped_pose = self._current_tcp_pose(planning_group)
        except TransformException as error:
            self.active_touch_probe = None
            self.ui.post(self.ui.touch_probe_failed, str(error))
            return
        touched = (
            copy.deepcopy(self.touch_probe_edge_pose)
            if self.touch_probe_edge_pose is not None
            else copy.deepcopy(stopped_pose)
        )
        edge_values = (
            touched.position.x, touched.position.y, touched.position.z
        )
        stopped_values = (
            stopped_pose.position.x,
            stopped_pose.position.y,
            stopped_pose.position.z,
        )
        braking_mm = tuple(
            (stopped_values[index] - edge_values[index]) * 1000.0
            for index in range(3)
        )
        self.ui.post(
            self.ui.log,
            f"Fastech DI0 CONTACT LATCH · {kind} · edge XYZ="
            f"({edge_values[0]:.6f}, {edge_values[1]:.6f}, "
            f"{edge_values[2]:.6f}) m · braking delta="
            f"({braking_mm[0]:+.3f}, {braking_mm[1]:+.3f}, "
            f"{braking_mm[2]:+.3f}) mm",
        )
        self.touch_probe_edge_pose = None
        self.ui.post(
            self.ui.apply_touch_capture,
            touched,
            planning_group,
            f"automatic probe:{kind}",
            start,
            stopped_pose,
            cancel_event,
        )

    def _joint_history(self, arm):
        lock = getattr(self, "measured_joint_snapshot_lock", None)
        if lock is None:
            return []
        with lock:
            return list((getattr(self, "measured_joint_history", None) or {}).get(arm) or ())

    def wait_until_arm_settled(self, arm, direction, t_cancel, timeout):
        """(ok, how): strict standstill, or (2026-11-23) a window after the cancel with no advance along the approach
        and only the servo's small settle (core.touch_stop_settle) - the strict test alone missed the 1 s settle and
        the controller-deactivation fallback kicked the arm."""
        from construct_robot.core.touch_stop_settle import settled
        deadline = time.monotonic() + timeout
        names = tuple(sorted(CONTROLLED_JOINT_NAMES[arm]))
        previous, stable_since, anchor = None, None, None
        while time.monotonic() < deadline:
            now = time.monotonic()
            received_at = self.last_measured_joints_at.get(arm)
            if received_at is None or now - received_at > 0.25:
                previous = stable_since = None
                time.sleep(0.02)
                continue
            try:
                current = tuple(self.latest_joint_positions[name] for name in names)
            except KeyError:
                time.sleep(0.02)
                continue
            if previous is not None and max(abs(a - b) for a, b in zip(current, previous)) <= 2e-5:
                if stable_since is None:
                    stable_since, anchor = now, previous
                if max(abs(a - b) for a, b in zip(current, anchor)) > TOUCH_STANDSTILL_DRIFT_RAD:
                    stable_since, anchor = now, current
                elif now - stable_since >= 0.30:
                    return True, "standstill"
            else:
                stable_since = None
            previous = current
            ok, advance, motion = settled(self._joint_history(arm), direction, t_cancel, now)
            if ok:
                return True, (f"settling, no advance along the approach ({1e3 * advance:+.3f} mrad, "
                              f"max joint {1e3 * motion:.3f} mrad / {1e3 * (now - t_cancel):.0f} ms)")
            time.sleep(0.02)
        return False, "not stopped"

    def _stop_motion_on_touch(self, arm, label):
        """Apply the seam-probe controlled-stop ladder to any guarded move."""
        from construct_robot.core.touch_stop_settle import approach_direction
        t_touch = time.monotonic()
        history = getattr(self, "_joint_history", None)
        direction = approach_direction(history(arm), t_touch) if history is not None else None
        handle = self.active_motion_goal
        action_finished = threading.Event()
        controller_deactivated = False
        if handle is not None:
            try:
                handle.get_result_async().add_done_callback(
                    lambda _future: action_finished.set()
                )
                handle.cancel_goal_async()
            except Exception as error:
                self.ui.post(
                    self.ui.log,
                    f"Fastech DI0 {label} action cancel warning: {error}",
                )

        # Prefer action cancellation while keeping the trajectory controller
        # active.  Deactivate/reactivate mode switches caused a visible kick at
        # contact and before retract.  Escalate only when cancellation cannot
        # establish standstill promptly.
        cancel_success, cancel_message = self.cancel_controller_goals(arm)
        self.ui.post(
            self.ui.log,
            f"Fastech DI0 direct trajectory cancel: "
            f"{'OK' if cancel_success else 'FAILED'} · {cancel_message}",
        )
        # 2026-11-12 02:30: the edge arrived while the search goal was still being dispatched; the cancel found
        # no goal (goals_canceling=0) and the 0.5 mm/s search went on. Repeat the cancel for a goal sent late.
        for _repeat in range(TOUCH_CANCEL_REPEATS):
            if action_finished.wait(timeout=TOUCH_CANCEL_REPEAT_S):
                break
            again, again_message = self.cancel_controller_goals(arm)
            cancel_success = cancel_success and again
            if not again or not again_message.endswith("goals_canceling=0"):
                self.ui.post(self.ui.log, f"Fastech DI0 repeated trajectory cancel: "
                                          f"{'OK' if again else 'FAILED'} · {again_message}")
        # Standstill measured against the joints at its start: a slow search (0.5 mm/s) moves each joint less
        # than the per-sample limit and used to pass as stationary.
        settle = getattr(self, "wait_until_arm_settled", None)
        if not cancel_success:
            stationary, how = False, "cancel failed"
        elif settle is not None:
            stationary, how = settle(arm, direction, t_touch, timeout=1.5)
        else:
            stationary = self.wait_until_arm_stopped(arm, timeout=1.0, max_drift_rad=TOUCH_STANDSTILL_DRIFT_RAD)
            how = "standstill"

        if cancel_success and stationary:
            self.ui.post(
                self.ui.log,
                f"Fastech DI0 smooth stop: action canceled · controller kept active · {how}",
            )
        else:
            controller_success, controller_message = self.switch_arm_controller(
                arm, False
            )
            controller_deactivated = bool(controller_success)
            # Deactivation already requests RB task_stop in the hardware
            # interface. Do not immediately issue a second task_stop.
            stationary = (
                controller_success
                and self.wait_until_arm_stopped(arm, timeout=1.0)
            )
            direct_stop_success, direct_stop_message = True, "not needed after controller stop"
            if not stationary:
                direct_stop_success, direct_stop_message = (
                    self.request_direct_motion_stop(arm)
                )
                stationary = self.wait_until_arm_stopped(arm)
            self.ui.post(
                self.ui.log,
                f"Fastech DI0 fallback controller stop: "
                f"{'OK' if controller_success else 'FAILED'} · "
                f"{controller_message}",
            )
            self.ui.post(
                self.ui.log,
                f"Fastech DI0 fallback RBPodo move_stop: "
                f"{'OK' if direct_stop_success else 'FAILED'} · "
                f"{direct_stop_message}",
            )
        if handle is not None and not action_finished.wait(timeout=2.0):
            self.ui.post(
                self.ui.log,
                "Touch action cleanup still pending; "
                f"measured standstill={'confirmed' if stationary else 'unconfirmed'}; "
                "automatic restore/retract inhibited",
            )
            return False, controller_deactivated
        return bool(stationary), controller_deactivated

    def restore_touch_controller(self, arm):
        """Never resume position control until fresh standstill and RB Idle."""
        if not self.wait_until_arm_stopped(arm):
            return False, "measured standstill unavailable; controller left inactive"
        if not self.wait_for_robot_idle(arm):
            return False, "fresh RB Idle unavailable; controller left inactive"
        return self.switch_arm_controller(arm, True)

    def cancel_controller_goals(self, arm):
        """Cancel every active FollowJointTrajectory goal for one arm."""
        client = self.joint_trajectory_cancel_clients.get(arm)
        if client is None or not client.wait_for_service(timeout_sec=0.25):
            return False, f"{arm} trajectory cancel service unavailable"
        request = CancelGoal.Request()
        # Zero UUID + zero timestamp means cancel all goals.
        try:
            response = wait_for_future(
                client.call_async(request), 1.0, "trajectory cancel",
                timeout_message="cancel response timed out",
            )
            code, count = int(response.return_code), len(response.goals_canceling)
        except Exception as error:
            return False, str(error)
        return code == CancelGoal.Response.ERROR_NONE, (
            f"return_code={code} · goals_canceling={count}"
        )

    def stop_sequence_equipment(self, devices):
        """Cancel every robot goal and escalate until measured motion stops."""
        # Operator STOP controls motion and welding outputs only. Keep Fastech
        # DO0 exactly as-is so stopping a robot does not disable touch sensing.
        results = [f"Fastech DO{FASTECH_TOUCH_OUTPUT_PORT} unchanged"]
        for device in tuple(dict.fromkeys(devices)):
            canceled, cancel_message = self.cancel_controller_goals(device)
            stationary = self.wait_until_device_stopped(device, timeout=1.5)
            if stationary:
                results.append(
                    f"{device}: stationary · cancel="
                    f"{'OK' if canceled else cancel_message}"
                )
            else:
                deactivated, deactivate_message = self.switch_arm_controller(
                    device, False
                )
                if device in ("left", "right"):
                    direct, direct_message = self.request_direct_motion_stop(device)
                else:
                    direct, direct_message = False, "head has no RBPodo move_stop"
                stopped_after_fallback = self.wait_until_device_stopped(device)
                results.append(
                    f"{device}: fallback stop="
                    f"{'OK' if stopped_after_fallback else 'FAILED'} · "
                    f"controller_off={deactivated} ({deactivate_message}) · "
                    f"move_stop={direct} ({direct_message})"
                )
        self.ui.post(self.ui.sequence_hard_stop_finished, results)

    def stop_touch_guarded_motion(self):
        """Stop a guarded named move using the seam-probe stop ladder."""
        if not self.touch_guard_stop_lock.acquire(blocking=False):
            return
        try:
            guard = self.active_touch_guard
            if guard is None:
                return
            arm, pose_name = guard
            self.touch_guard_triggered.set()
            self.touch_guard_stop_success = False
            stationary, controller_deactivated = self._stop_motion_on_touch(
                arm, f"guarded named pose {pose_name}"
            )
            restored = True
            restore_message = "controller remained active"
            if controller_deactivated and stationary:
                restored, restore_message = self.restore_touch_controller(arm)
                self.ui.post(
                    self.ui.log,
                    f"Fastech DI0 guarded motion controller restore: "
                    f"{'OK' if restored else 'FAILED'} · {restore_message}",
                )
            self.touch_guard_stop_success = bool(stationary and restored)
            if not stationary:
                self.ui.post(
                    self.ui.error,
                    f"Fastech DI0 detected during {pose_name}, but stop/action completion "
                    "was not confirmed (see stop and cleanup logs)",
                )
            elif not restored:
                self.ui.post(
                    self.ui.error,
                    f"Fastech DI0 stopped {pose_name}, but controller restore failed: "
                    f"{restore_message}",
                )
        finally:
            # The Fastech DI0 edge terminates only this guarded execution.  Drop the
            # guard as soon as stop/recovery finishes so a later command can
            # move again (including a deliberate retraction while Fastech DI0 is
            # still high).  A new stop requires Fastech DI0 to release and rise again.
            if self.active_touch_guard == guard:
                self.active_touch_guard = None
            self.touch_guard_stop_complete.set()
            self.touch_guard_stop_lock.release()

    def request_direct_motion_stop(self, arm):
        """Request RBPodo move_stop; this is a controlled stop, not E-stop."""
        client = self.move_stop_clients.get(arm)
        if client is None or not client.wait_for_service(timeout_sec=0.25):
            return False, f"/{arm}_rbpodo_hardware/move_stop unavailable"
        request = MoveStop.Request()
        request.timeout = 2.0
        try:
            response = wait_for_future(
                client.call_async(request), 3.0, "controlled move_stop",
                timeout_message="service response timed out",
            )
            return bool(response.success), "controlled move_stop completed"
        except Exception as error:
            return False, str(error)

    def switch_arm_controller(self, arm, activate):
        """Deactivate to stop command streaming, or reactivate for return."""
        client = self.controller_switch_client
        controller = CONTROLLER_NAMES[arm]
        if not client.wait_for_service(timeout_sec=0.5):
            return False, "/controller_manager/switch_controller unavailable"
        request = SwitchController.Request()
        if activate:
            request.activate_controllers = [controller]
        else:
            request.deactivate_controllers = [controller]
        request.strictness = SwitchController.Request.BEST_EFFORT
        request.activate_asap = True
        request.timeout.sec = 3
        try:
            response = wait_for_future(
                client.call_async(request), 4.0, controller,
                timeout_message=f"{controller} switch timed out",
            )
            success = bool(response.ok)
        except Exception as error:
            return False, str(error)
        action = "activated" if activate else "deactivated"
        if not success:
            return False, f"{controller} failed to become {action}"
        expected_state = "active" if activate else "inactive"
        if not self.wait_for_controller_state(controller, expected_state):
            return False, (
                f"{controller} did not report {expected_state} after switch"
            )
        return True, f"{controller} {action}"

    def set_keyboard_velocity_controller_enabled(self, arm, enable):
        """Hand keyboard teaching the arm, or return it to trajectories."""
        if self.keyboard_servo is not None:
            return self._set_keyboard_servo_enabled(arm, enable)
        if not enable:
            self.clear_keyboard_velocity()
            # A fixed 100 ms delay does not prove braking has finished.
            # JTC must sample a stationary measured pose when taking ownership.
            if not self.wait_until_arm_stopped(arm, timeout=3.0):
                return False, "Keyboard exit blocked: measured joints have not stopped"
        trajectory_controller = CONTROLLER_NAMES[arm]
        velocity_controller = KEYBOARD_VELOCITY_CONTROLLER_NAMES[arm]
        activate = velocity_controller if enable else trajectory_controller
        deactivate = trajectory_controller if enable else velocity_controller
        client = self.controller_switch_client
        if not client.wait_for_service(timeout_sec=1.0):
            return False, "/controller_manager/switch_controller unavailable"
        request = SwitchController.Request()
        request.activate_controllers = [activate]
        request.deactivate_controllers = [deactivate]
        request.strictness = SwitchController.Request.STRICT
        request.activate_asap = True
        request.timeout.sec = 3
        finished = threading.Event()
        outcome = {}

        def response_ready(future):
            try:
                outcome["success"] = bool(future.result().ok)
            except Exception as error:
                outcome["error"] = str(error)
            finished.set()

        client.call_async(request).add_done_callback(response_ready)
        if not finished.wait(timeout=4.0):
            return False, "keyboard controller exchange timed out"
        if "error" in outcome:
            return False, outcome["error"]
        if not outcome.get("success", False):
            return False, (
                f"controller_manager rejected {deactivate} -> {activate}"
            )
        if not self.wait_for_controller_state(activate, "active"):
            return False, f"{activate} did not become active"
        if not self.wait_for_controller_state(deactivate, "inactive"):
            return False, f"{deactivate} did not become inactive"
        return True, f"{deactivate} -> {activate}"

    def _set_keyboard_servo_enabled(self, arm, enable):
        """Start/stop the jog stream on the arm's JTC; no controller exchange."""
        if enable:
            if not self.wait_for_controller_state(
                CONTROLLER_NAMES[arm], "active", timeout=1.0
            ):
                return False, f"{CONTROLLER_NAMES[arm]} is not active"
            pivot = (getattr(self, "keyboard_pivot_offsets", None) or {}).get(arm)
            return self.keyboard_servo.enable(arm, pivot)
        self.clear_keyboard_velocity()
        stopped = self.wait_until_arm_stopped(arm, timeout=3.0)
        # Always leave Servo mode, even if still coasting: stopping Servo
        # holds the last command and restores the JTC's normal start state.
        success, message = self.keyboard_servo.disable(arm)
        if not stopped:
            return False, (
                "measured joints had not stopped before Servo exit; "
                f"{message}"
            )
        return success, message

    def wait_for_controller_state(self, controller, expected, timeout=3.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            finished = threading.Event()
            outcome = {}

            def response_ready(future):
                try:
                    outcome["response"] = future.result()
                except Exception as error:
                    outcome["error"] = str(error)
                finished.set()

            self.controller_list_client.call_async(
                ListControllers.Request()
            ).add_done_callback(response_ready)
            if finished.wait(timeout=0.5) and "response" in outcome:
                states = {
                    item.name: item.state
                    for item in outcome["response"].controller
                }
                if states.get(controller) == expected:
                    return True
            time.sleep(0.05)
        return False

    def wait_until_arm_stopped(self, arm, timeout=3.0, stable_duration_s=0.30, max_drift_rad=None):
        """Confirm measured joints remain still before capturing the touch."""
        return self.wait_until_device_stopped(
            arm, timeout, stable_duration_s=stable_duration_s, max_drift_rad=max_drift_rad
        )

    def wait_for_robot_idle(self, arm, timeout=2.5):
        """Wait until the RB motion task has fully left its moving state."""
        deadline = time.monotonic() + timeout
        stable_since = None
        while time.monotonic() < deadline:
            now = time.monotonic()
            received_at = self.last_motion_state_at.get(arm)
            fresh = received_at is not None and now - received_at <= 0.25
            if fresh and self.latest_robot_motion_state.get(arm) == 1:
                stable_since = stable_since or now
                if now - stable_since >= 0.15:
                    return True
            else:
                stable_since = None
            time.sleep(0.02)
        return False

    def wait_until_device_stopped(
        self, device, timeout=3.0, stable_duration_s=0.30, max_drift_rad=None
    ):
        """Confirm a controlled arm or head remains measurably stationary.

        ``max_drift_rad``: also require every joint to stay within this of its value at the start of the stable
        window (a slow, steady motion passes the per-sample check).
        """
        names = tuple(sorted(CONTROLLED_JOINT_NAMES[device]))
        deadline = time.monotonic() + timeout
        previous = None
        stable_since = None
        while time.monotonic() < deadline:
            if device in ("left", "right"):
                received_at = self.last_measured_joints_at.get(device)
                if received_at is None or time.monotonic() - received_at > 0.25:
                    previous = None
                    stable_since = None
                    time.sleep(0.02)
                    continue
            try:
                current = tuple(self.latest_joint_positions[name] for name in names)
            except KeyError:
                time.sleep(0.02)
                continue
            now = time.monotonic()
            if previous is not None:
                maximum_delta = max(
                    abs(value - old)
                    for value, old in zip(current, previous)
                )
                if maximum_delta <= 2e-5:
                    if stable_since is None:
                        stable_since, anchor = now, previous
                    drift = max(abs(value - old) for value, old in zip(current, anchor))
                    if max_drift_rad is not None and drift > max_drift_rad:
                        stable_since, anchor = now, current          # still creeping: restart the window
                    elif now - stable_since >= float(stable_duration_s):
                        return True
                else:
                    stable_since = None
            previous = current
            time.sleep(0.02)
        return False

    def return_touch_probe(
        self,
        planning_group,
        touched,
        start,
        speed,
        step,
        probe_kind,
        settle_seconds,
        cancel_event=None,
    ):
        """Execute the reverse probe path back to its captured start pose."""
        if cancel_event is None:
            cancel_event = self.touch_probe_cancel_event
        try:
            arm = planning_group.removesuffix("_manipulator")
            self.ui.post(
                self.ui.log,
                f"Fastech DI0 {probe_kind} standstill dwell · "
                f"{settle_seconds:.1f} seconds",
            )
            time.sleep(settle_seconds)
            if cancel_event.is_set() or cancel_event is not self.touch_probe_cancel_event:
                raise RuntimeError("Touch probe canceled; automatic retract inhibited")
            if self.touch_probe_controller_deactivated:
                activated, activation_message = self.restore_touch_controller(arm)
                if not activated:
                    raise RuntimeError(activation_message)
                self.touch_probe_controller_deactivated = False
            if not self.wait_until_arm_stopped(arm):
                raise RuntimeError("Standstill lost before retract")
            if cancel_event.is_set() or cancel_event is not self.touch_probe_cancel_event:
                raise RuntimeError("Touch probe canceled; automatic retract inhibited")
            # The captured contact/stopped pose can precede settling or a
            # controller exchange. Plan from the actual pose at retract time.
            current_pose = self._path_start_tcp_pose(planning_group)
            points = linear_pose_waypoints(current_pose, start, 2)
            success, message = self.run_sequence_cartesian_motion(
                {
                    "planning_group": planning_group,
                    "interpolation_step": step,
                    "velocity_scale": speed,
                    "points": points,
                },
                True,
            )
        except (RuntimeError, ValueError, TransformException) as error:
            success, message = False, str(error)
        if cancel_event is self.touch_probe_cancel_event:
            self.active_touch_probe = None
        self.ui.post(
            self.ui.touch_probe_return_finished,
            success,
            message,
            probe_kind,
        )

    def clear_touch_probe(self, cancel_return=True):
        """Disarm contact detection; explicit stop/failure also cancels retract."""
        if cancel_return:
            self.touch_probe_cancel_event.set()
        self.active_touch_probe = None
        self.touch_probe_edge_pose = None
        self.touch_probe_stop_requested.set()

    def stop_auto_motion(self, arm):
        """Stop any auto-seam motion and restore an idle active controller."""
        self.clear_touch_probe()
        handle = self.active_motion_goal
        if handle is not None:
            try:
                handle.cancel_goal_async()
            except Exception as error:
                self.ui.post(self.ui.log, f"STOP AUTO cancel warning: {error}")
        stopped, message = self.switch_arm_controller(arm, False)
        if not stopped:
            fallback, fallback_message = self.request_direct_motion_stop(arm)
            message = f"{message}; fallback={fallback}: {fallback_message}"
        stationary = self.wait_until_arm_stopped(arm)
        activated, activation_message = False, "stop unconfirmed; automatic restore inhibited"
        if stationary and stopped:
            activated, activation_message = self.restore_touch_controller(arm)
        self.active_touch_probe = None
        success = stationary and activated
        self.ui.post(
            self.ui.auto_seam_stop_finished,
            success,
            f"{message}; {activation_message}",
        )

    def plan_initial_state(
        self,
        planning_group,
        joint_names,
        positions,
        velocity_scale,
        pose_name=None,
        target_tcp=None,
        *,
        hbeam_p1_position=None,
    ):
        self.initial_planned_trajectory = None
        self.initial_planned_pose_name = None
        self.initial_planned_group = None
        self.initial_planned_target = None
        try:
            self.validate_named_pose_recall(
                pose_name, planning_group, joint_names, positions, target_tcp)
        except (RuntimeError, ValueError, TransformException) as error:
            self.ui.post(self.ui.error, f"Named pose recall blocked: {error}")
            return
        if hbeam_p1_position is not None:
            end = "START" if pose_name == "weld_start" else "GOAL"
            label = f"{hbeam_p1_position} P1 {end}"
            try:
                valid, contacts, _ = self.check_state_validity(
                    planning_group, joint_names, positions, timeout=2.0)
            except (RuntimeError, TimeoutError) as error:
                self.ui.post(self.ui.error, f"{label} 목표 검사 실패 · {error}")
                return
            if not valid:
                detail = " · ".join(contacts[:3]) or "MoveIt 상태 검사 거절"
                self.ui.post(self.ui.error, f"{label} 보정 목표 자세 충돌 · {detail}")
                return
        self.initial_planned_target = (
            planning_group, tuple(joint_names), tuple(positions),
            copy.deepcopy(target_tcp))
        try:
            current_positions = [
                self.latest_joint_positions[name] for name in joint_names
            ]
        except KeyError:
            self.ui.post(
                self.ui.error,
                "Complete measured joint state is unavailable",
            )
            return
        tcp_target = bool(
            pose_name in TCP_POSE_TEACHING_POSES
            and pose_is_valid(target_tcp)
        )
        if tcp_target:
            try:
                current_tcp = self._path_start_tcp_pose(planning_group)
            except TransformException as error:
                self.ui.post(self.ui.error, f"Current TCP lookup failed: {error}")
                return
            target_delta = math.sqrt(sum(
                (
                    getattr(current_tcp.position, axis)
                    - getattr(target_tcp.position, axis)
                ) ** 2
                for axis in ("x", "y", "z")
            ))
            orientation_delta = quaternion_angular_distance(
                current_tcp.orientation, target_tcp.orientation
            )
            already_at_target = (
                target_delta <= 0.001 and orientation_delta <= 0.01
            )
        else:
            maximum_delta = max(
                abs(current - target)
                for current, target in zip(current_positions, positions)
            )
            already_at_target = maximum_delta <= 0.002
        if already_at_target:
            self.ui.post(
                self.ui.pipeline_result,
                "Already at selected corrected XYZ + taught orientation"
                if tcp_target
                else "Already at selected taught pose · no plan required",
            )
            return
        if tcp_target:
            self._plan_named_tcp_linear(
                planning_group,
                current_tcp,
                target_tcp,
                tuple(positions),
                velocity_scale,
                pose_name,
            )
            return
        if not self.move_group_client.wait_for_server(timeout_sec=3.0):
            self.ui.post(self.ui.error, "MoveGroup action server unavailable")
            return
        goal = MoveGroup.Goal()
        goal.request.group_name = planning_group
        goal.request.num_planning_attempts = 5
        goal.request.allowed_planning_time = 5.0
        goal.request.start_state.is_diff = True
        goal.request.max_velocity_scaling_factor = velocity_scale
        goal.request.max_acceleration_scaling_factor = velocity_scale
        constraints = Constraints()
        for name, position in zip(joint_names, positions):
            constraint = JointConstraint()
            constraint.joint_name = name
            constraint.position = position
            constraint.tolerance_above = 0.001
            constraint.tolerance_below = 0.001
            constraint.weight = 1.0
            constraints.joint_constraints.append(constraint)
        goal.request.goal_constraints.append(constraints)
        goal.planning_options.plan_only = True
        goal.planning_options.look_around = False
        goal.planning_options.replan = False
        self.ui.post(
            self.ui.pipeline_waiting,
            "Planning to selected taught joint angles",
        )
        future = self.move_group_client.send_goal_async(goal)
        target_positions = tuple(positions)
        future.add_done_callback(
            lambda result: self._initial_plan_goal_response(
                result,
                planning_group,
                target_positions,
                velocity_scale,
                pose_name,
            )
        )

    def hbeam_approach_fraction(self, group, names, positions, target, step_m):
        """Read the contiguous collision-checked portion of one Cartesian segment."""
        request = GetCartesianPath.Request()
        request.header.frame_id = "World"
        request.start_state.is_diff = True
        request.start_state.joint_state.name = list(names)
        request.start_state.joint_state.position = list(positions)
        request.group_name = group
        request.link_name = tip_link_for_group(group)
        request.waypoints = [target]
        request.max_step = step_m
        request.avoid_collisions = True
        response = self._call_service(self.cartesian_planning_client, request, 5.0, "/compute_cartesian_path")
        if response.error_code.val != MoveItErrorCodes.SUCCESS:
            raise RuntimeError(f"H형강 직선 접근 MoveIt 코드 {response.error_code.val}")
        return float(response.fraction)

    def _plan_named_tcp_linear(
        self,
        planning_group,
        current_tcp,
        target_tcp,
        target_positions,
        velocity_scale,
        pose_name,
    ):
        """Plan current TCP→named TCP as linear XYZ plus quaternion SLERP."""
        if not self.cartesian_planning_client.wait_for_service(timeout_sec=3.0):
            self.ui.post(
                self.ui.error, "/compute_cartesian_path service unavailable"
            )
            return
        try:
            waypoints = named_tcp_linear_waypoints(current_tcp, target_tcp)
        except ValueError as error:
            self.ui.post(self.ui.error, f"Named TCP path failed: {error}")
            return
        request = GetCartesianPath.Request()
        request.header.frame_id = "World"
        request.start_state.is_diff = True
        request.group_name = planning_group
        request.link_name = tip_link_for_group(planning_group)
        # The current state is already the path start.  Send every sampled
        # pose after it so MoveIt follows the explicit SLERP sequence.
        request.waypoints = copy.deepcopy(waypoints[1:])
        request.max_step = 0.005
        request.jump_threshold = 0.0
        request.avoid_collisions = True
        self.ui.post(
            self.ui.pipeline_waiting,
            f"Planning named TCP linear path · {len(waypoints)} SLERP samples",
        )
        finished = threading.Event()
        outcome = {}

        def response_ready(future):
            try:
                outcome["response"] = future.result()
            except Exception as error:
                outcome["error"] = str(error)
            finished.set()

        self.cartesian_planning_client.call_async(request).add_done_callback(
            response_ready
        )
        if not finished.wait(timeout=30.0):
            self.ui.post(self.ui.error, "Named TCP Cartesian planning timed out")
            return
        if "error" in outcome:
            self.ui.post(
                self.ui.error,
                f"Named TCP Cartesian planning failed: {outcome['error']}",
            )
            return
        response = outcome["response"]
        if response.fraction < 0.999:
            self.ui.post(
                self.ui.error,
                f"Named TCP Cartesian path planned only "
                f"{response.fraction:.1%}",
            )
            return
        try:
            fidelity = self._verify_named_tcp_path(
                planning_group, request.waypoints, response.solution
            )
        except Exception as error:  # noqa: BLE001 - every failure refuses the plan
            self.ui.post(self.ui.error, f"Named TCP path refused: {error}")
            return
        scale_trajectory_speed(response.solution, velocity_scale)
        display = DisplayTrajectory()
        display.trajectory_start = response.start_state
        display.trajectory.append(response.solution)
        self.initial_planned_trajectory = copy.deepcopy(response.solution)
        self.initial_planned_pose_name = pose_name
        self.initial_planned_group = planning_group
        self.display_trajectory_publisher.publish(display)
        self.ui.post(
            self.ui.initial_position_plan_ready,
            planning_group,
            target_positions,
            velocity_scale,
            "Named TCP linear plan shown in RViz · XYZ linear + orientation SLERP · "
            + describe_fidelity(fidelity),
        )

    def _planning_chain(self, planning_group):
        chains = self.__dict__.setdefault("_planning_chains", {})
        chain = chains.get(planning_group)
        if chain is None:
            urdf = self.__dict__.get("_robot_description_xml") or fetch_robot_description(self)
            self.__dict__["_robot_description_xml"] = urdf
            chain = planning_frame_chain(urdf, "World", planning_group)
            chains[planning_group] = chain
        return chain

    def _verify_named_tcp_path(self, planning_group, waypoints, trajectory):
        """Same IK-branch check as the Cartesian server, for direct MoveIt plans."""
        return verify_path_fidelity(self._planning_chain(planning_group), waypoints, trajectory)

    def path_start_joints(self, step, seed_joints=None):
        """IK of the path's first pose (planning group order), seeded with
        ``seed_joints`` ({name: rad}) when complete, else the current joints."""
        names = list(self._planning_chain(step["planning_group"]).joint_names)
        current = seed_joints if seed_joints and all(name in seed_joints for name in names) \
            else (getattr(self, "latest_joint_positions", {}) or {})
        if not all(name in current for name in names):
            raise RuntimeError("current joint state unavailable")
        seed = [float(current[name]) for name in names]
        target = step["points"][0]
        positions = self._cleaner_corrected_joint_target(
            dict(step, joint_names=names, positions=seed), target)
        return names, [nearest_joint_turn(q, s) for q, s in zip(positions, seed)]

    def joints_within(self, names, positions, tolerance_rad):
        current = getattr(self, "latest_joint_positions", {}) or {}
        if not all(name in current for name in names):
            return False
        return max(abs(current[name] - q) for name, q in zip(names, positions)) <= tolerance_rad

    def _initial_plan_goal_response(
        self,
        future,
        planning_group,
        target_positions,
        velocity_scale,
        pose_name,
    ):
        try:
            goal_handle = future.result()
        except Exception as error:
            self.ui.post(
                self.ui.error,
                f"Taught-pose plan failed: {error}",
            )
            return
        if not goal_handle.accepted:
            self.ui.post(self.ui.error, "Taught-pose plan was rejected")
            return
        goal_handle.get_result_async().add_done_callback(
            lambda result: self._initial_plan_result(
                result,
                planning_group,
                target_positions,
                velocity_scale,
                pose_name,
            )
        )

    def _initial_plan_result(
        self,
        future,
        planning_group,
        target_positions,
        velocity_scale,
        pose_name,
    ):
        try:
            result = future.result().result
        except Exception as error:
            self.ui.post(
                self.ui.error,
                f"Taught-pose plan failed: {error}",
            )
            return
        if result.error_code.val != 1:
            self.ui.post(
                self.ui.error,
                "Taught-pose plan failed "
                f"(MoveIt code {result.error_code.val})",
            )
            return
        display = DisplayTrajectory()
        display.trajectory_start = result.trajectory_start
        display.trajectory.append(result.planned_trajectory)
        self.initial_planned_trajectory = copy.deepcopy(
            result.planned_trajectory
        )
        self.initial_planned_pose_name = pose_name
        self.initial_planned_group = planning_group
        self.display_trajectory_publisher.publish(display)
        self.ui.post(
            self.ui.initial_position_plan_ready,
            planning_group,
            target_positions,
            velocity_scale,
            "Taught-pose plan shown in RViz · ready to execute",
        )

    def execute_initial_plan(self):
        if not self.execute_motion_enabled:
            self.ui.post(
                self.ui.error,
                "Taught-pose execution is disabled by launch "
                "configuration",
            )
            return
        trajectory = self.initial_planned_trajectory
        if trajectory is None:
            self.ui.post(self.ui.error, "Plan the selected taught pose first")
            return
        target = self.initial_planned_target
        if target is None:
            self.ui.post(self.ui.error, "Saved named-pose target is unavailable; re-plan")
            return
        try:
            self.validate_named_pose_recall(self.initial_planned_pose_name, *target)
        except (RuntimeError, ValueError, TransformException) as error:
            self.ui.post(self.ui.error, f"Named pose recall blocked: {error}")
            return
        if not self.execute_trajectory_client.wait_for_server(timeout_sec=3.0):
            self.ui.post(
                self.ui.error,
                "ExecuteTrajectory action server unavailable",
            )
            return
        pose_name = self.initial_planned_pose_name
        planning_group = self.initial_planned_group
        self.initial_planned_trajectory = None
        self.initial_planned_pose_name = None
        self.initial_planned_group = None
        self.initial_planned_target = None
        touch_guarded = bool(
            pose_name in TOUCH_GUARDED_TEACHING_POSES and planning_group
        )
        if touch_guarded:
            arm = planning_group.removesuffix("_manipulator")
            if self.node_touch_input_states.get(arm) is None:
                self.ui.post(
                    self.ui.error,
                    "Fastech DI0 is unavailable; guarded execution was not started",
                )
                return
            if self.node_touch_input_states.get(arm):
                self.ui.post(
                    self.ui.log,
                    "Fastech DI0 is already ON; new taught-pose execution is allowed. "
                    "Guard will stop only after Fastech DI0 releases and rises again",
                )
            self.touch_guard_triggered.clear()
            self.touch_guard_stop_complete.clear()
            self.touch_guard_stop_success = False
            self.active_touch_guard = (arm, pose_name)
            self.ui.post(
                self.ui.log,
                f"Fastech DI0 stop guard armed for approved taught pose: {pose_name}",
            )
        goal = ExecuteTrajectory.Goal()
        goal.trajectory = trajectory
        self.ui.post(
            self.ui.pipeline_waiting,
            "Executing the approved taught-pose plan",
        )
        future = self.execute_trajectory_client.send_goal_async(goal)
        future.add_done_callback(
            lambda result: self._initial_execute_goal_response(
                result, touch_guarded
            )
        )

    def _initial_execute_goal_response(self, future, touch_guarded=False):
        try:
            goal_handle = future.result()
        except Exception as error:
            if touch_guarded:
                self.active_touch_guard = None
            self.ui.post(
                self.ui.error,
                f"Taught-pose execution failed: {error}",
            )
            return
        if not goal_handle.accepted:
            if touch_guarded:
                self.active_touch_guard = None
            self.ui.post(self.ui.error, "Taught-pose execution rejected")
            return
        self.active_motion_goal = goal_handle
        if touch_guarded and self.touch_guard_triggered.is_set():
            goal_handle.cancel_goal_async()
        goal_handle.get_result_async().add_done_callback(
            lambda result: self._initial_execute_result(result, touch_guarded)
        )

    def _initial_execute_result(self, future, touch_guarded=False):
        self.active_motion_goal = None
        try:
            result = future.result().result
        except Exception as error:
            self.ui.post(
                self.ui.error,
                f"Taught-pose execution failed: {error}",
            )
            if touch_guarded:
                self.active_touch_guard = None
            return
        if touch_guarded and self.touch_guard_triggered.is_set():
            stop_complete = self.touch_guard_stop_complete.wait(timeout=5.0)
            stop_success = self.touch_guard_stop_success
            self.active_touch_guard = None
            if not stop_complete:
                self.ui.post(
                    self.ui.error,
                    "Guarded taught-pose action ended, but Fastech DI0 stop cleanup timed out",
                )
            elif not stop_success:
                self.ui.post(
                    self.ui.error,
                    "Guarded taught-pose action ended, but controller recovery failed",
                )
            else:
                self.ui.post(
                    self.ui.pipeline_result,
                    "Guarded taught-pose execution stopped by Fastech DI0 · "
                    "execution closed · ready for the next command",
                )
            return
        if touch_guarded:
            self.active_touch_guard = None
        if result.error_code.val != 1:
            self.ui.post(
                self.ui.error,
                "Taught-pose execution failed "
                f"(MoveIt code {result.error_code.val})",
            )
            return
        self.ui.post(
            self.ui.initial_position_execution_finished,
            "Robot reached the selected taught pose",
        )

    def release_servo_hold_after_arrival(self, arm):
        """End the post-trajectory Servo-J hold once the arm is stationary.

        Not called automatically: releasing the hold moves the RB servo->Idle
        settle to arrival, but every following trajectory then starts from RB
        Idle and gets the mirror-image Idle->servo start kick.  Kept for
        attended diagnostics of that RB mode transition.
        """
        if not self.wait_until_arm_stopped(arm, timeout=2.0):
            self.ui.post(
                self.ui.log,
                f"{arm.upper()} Servo-J hold kept · arm not stationary after arrival",
            )
            return False, "arm not stationary"
        client = self.servo_hold_release_clients.get(arm)
        if client is None or not client.wait_for_service(timeout_sec=0.5):
            self.ui.post(
                self.ui.log,
                f"{arm.upper()} Servo-J hold release unavailable · "
                "hardware without release_servo_hold",
            )
            return False, "release_servo_hold unavailable"
        finished = threading.Event()
        outcome = {}

        def response_ready(future):
            try:
                response = future.result()
                outcome["success"] = bool(response.success)
                outcome["message"] = str(response.message)
            except Exception as error:
                outcome["success"] = False
                outcome["message"] = str(error)
            finished.set()

        client.call_async(Trigger.Request()).add_done_callback(response_ready)
        if not finished.wait(timeout=2.0):
            outcome = {"success": False, "message": "release response timed out"}
        self.ui.post(
            self.ui.log,
            f"{arm.upper()} Servo-J hold after taught pose · "
            f"{'released' if outcome['success'] else 'kept'} · {outcome['message']}",
        )
        return outcome["success"], outcome["message"]

    def generate_weave(
        self,
        source_points,
        amplitude,
        cycles,
        samples_per_cycle,
        transverse_axis,
        pattern,
        visible,
        transverse_vector=None,
        circle_plane="cross_section",
        start_side="left",
    ):
        """Preview a weave.

        ``transverse_vector`` is the sensed weave direction (``e_w``) when the
        seam has been touch-corrected.  It must be threaded through here, not
        just into the sequence builder: without it the preview draws a weave
        about a generic tool/world axis while the executed weld runs about the
        wall/floor bisector, which on a fillet joint differ by 45 degrees.
        """
        try:
            if pattern == "circle":
                points = circular_weaving_from_path(
                    source_points, amplitude, cycles, samples_per_cycle,
                    transverse_axis, transverse_vector, circle_plane,
                )
            else:
                points = weaving_from_path(
                    source_points, amplitude, cycles, samples_per_cycle,
                    transverse_axis, transverse_vector, pattern=pattern,
                    start_side=start_side,
                )
        except ValueError as error:
            self.ui.post(self.ui.error, f"Weave generation failed: {error}")
            return
        self.publish_points(points, visible)
        self.ui.post(self.ui.set_new_points, points, "weave")
        if transverse_vector is None:
            source = f"axis={transverse_axis}"
        else:
            source = (
                "sensed e_w=("
                f"{transverse_vector[0]:+.6f}, {transverse_vector[1]:+.6f}, "
                f"{transverse_vector[2]:+.6f})"
            )
        self.ui.post(
            self.ui.log,
            f"Applied {pattern} weave to taught seam · "
            f"radius/amplitude={amplitude:.3f} m, cycles={cycles}, "
            f"{source}",
        )

    def capture_tcp(self, replace_index, visible, planning_group):
        try:
            pose = self._current_tcp_pose(planning_group)
        except TransformException as error:
            self.ui.post(self.ui.error, f"TCP capture failed: {error}")
            return
        self.ui.post(
            self.ui.apply_captured_tcp,
            pose,
            replace_index,
            visible,
        )

    def capture_linear_tcp(self, endpoint_index, planning_group):
        try:
            name = "weld_start" if endpoint_index == 0 else "weld_end"
            joint_names, positions, pose, provenance = self.capture_measured_teaching_snapshot(
                planning_group, name)
        except (RuntimeError, ValueError, TransformException) as error:
            self.ui.post(self.ui.error, f"Teaching capture rejected: {error}")
            return
        self.ui.post(
            self.ui.apply_linear_tcp,
            endpoint_index,
            pose,
            planning_group,
            tuple(joint_names),
            tuple(positions),
            provenance,
        )

    def generate_tcp_line(self, start, end, count, visible):
        try:
            points = linear_pose_waypoints(start, end, count)
        except ValueError as error:
            self.ui.post(self.ui.error, f"TCP line generation failed: {error}")
            return
        distance = math.sqrt(
            (end.position.x - start.position.x) ** 2
            + (end.position.y - start.position.y) ** 2
            + (end.position.z - start.position.z) ** 2
        )
        self.publish_points(points, visible)
        self.ui.post(self.ui.set_new_points, points, "tcp_line")
        self.ui.post(
            self.ui.log,
            f"Generated endpoint-to-endpoint linear 6D path · "
            f"distance={distance * 1000.0:.1f} mm · {count} poses",
        )

    def submit_cartesian_motion(
        self,
        points,
        velocity_scale,
        interpolation_step,
        visualize_path,
        execute_requested,
        reuse_approved_plan,
        planning_group,
        tcp_speed_m_s=0.0,
        linear_motion_profile=False,
    ):
        if not points:
            self.ui.post(self.ui.error, "Create weld points first")
            return
        if not self.cartesian_motion_client.wait_for_server(timeout_sec=3.0):
            self.ui.post(
                self.ui.error,
                "cartesian_path action server unavailable",
            )
            return
        goal = CartesianPath.Goal()
        goal.planning_group = planning_group
        goal.interpolation_step = interpolation_step
        goal.velocity_scale = velocity_scale
        goal.tcp_speed_m_s = float(tcp_speed_m_s)
        goal.execute_requested = execute_requested
        goal.reuse_approved_plan = reuse_approved_plan
        goal.visualize_path = visualize_path
        goal.linear_motion_profile = bool(linear_motion_profile)
        goal.waypoints = points
        self.request_execution = execute_requested
        self.ui.post(
            self.ui.begin,
            velocity_scale,
            execute_requested,
            tcp_speed_m_s,
        )
        self.active_motion_goal = None
        future = self.cartesian_motion_client.send_goal_async(
            goal,
            feedback_callback=self._cartesian_feedback_received,
        )
        future.add_done_callback(self._cartesian_goal_response)

    def _resolve_touch_guard_joint_edge(self, arm, planning_group):
        snapshot, received_at, stamped_at = self.touch_guard_joint_edge or (None, 0., 0.)
        if snapshot is None:
            raise RuntimeError("DI0 접촉 시 관절 상태 기록 없음")
        age_ms = 1000.0 * max(received_at - snapshot["received_monotonic"], stamped_at - snapshot["stamp_sec"])
        if age_ms > float(self.get_parameter("teaching_joint_state_max_age_ms").value):
            raise RuntimeError(f"DI0 접촉 시 관절 상태가 오래됨 ({age_ms:.0f} ms)")
        names = sorted(CONTROLLED_JOINT_NAMES[arm])
        pose = self._fk_pose_for_joints(planning_group, names, [snapshot["positions"][name] for name in names])
        if not pose_is_valid(pose):
            raise RuntimeError("DI0 접촉 시 관절 좌표의 FK가 유효하지 않음")
        self.touch_guard_edge_pose = pose
        return age_ms

    def run_sequence_cartesian_motion(self, step, execute_requested, track_goal=True):
        """Plan or execute one stored path and block only the worker thread.

        ``track_goal=False`` (plan-only background planning) keeps the goal out
        of ``active_motion_goal``, which the touch guard cancels.
        """
        goal = CartesianPath.Goal()
        goal.planning_group = step["planning_group"]
        goal.interpolation_step = step["interpolation_step"]
        goal.velocity_scale = step["velocity_scale"]
        goal.tcp_speed_m_s = float(step.get("tcp_speed_m_s", 0.0))
        goal.execute_requested = bool(execute_requested)
        # A weld path pre-planned before ARC ON executes that exact approved
        # trajectory instead of re-planning while the arc is burning.
        goal.reuse_approved_plan = bool(
            execute_requested and step.get("reuse_approved_plan", False)
        )
        goal.visualize_path = True
        goal.linear_motion_profile = bool(step.get("linear_motion_profile", False))
        goal.waypoints = copy.deepcopy(step["points"])
        goal.waypoint_hold_s = list(step.get("waypoint_hold_s", []))
        goal.start_joint_positions = [float(v) for v in step.get("start_joint_positions", [])]
        goal.weave_acceleration_factor = float(step.get("weave_acceleration_factor", 1.0))
        touch_guarded = bool(execute_requested and step.get("touch_guard", False))
        use_joint_edge = touch_guarded and bool(step.get("plate_groove_entry") or step.get("capture_touch_joint_edge"))
        arm = step["planning_group"].removesuffix("_manipulator")
        guard_name = step.get("path_kind", "Cartesian approach")
        if touch_guarded:
            if self.node_touch_input_states.get(arm) is None:
                return False, (
                    f"Fastech DI0 is unavailable; {guard_name} was not started"
                )
            if self.node_touch_input_states.get(arm):
                if step.get("accept_initial_touch", False):
                    return True, (
                        f"{guard_name} already at START contact (Fastech DI0 ON) · "
                        "approach skipped and weld stages will continue"
                    )
                if not step.get("allow_initial_touch_motion", False):
                    return False, (
                        f"Fastech DI0 is already ON; {guard_name} was not started"
                    )
                self.ui.post(
                    self.ui.log,
                    f"{guard_name} starts while Fastech DI0 is ON · Cartesian "
                    "retraction allowed; guard waits for a new rising edge",
                )
            self.touch_guard_triggered.clear()
            self.touch_guard_stop_complete.clear()
            self.touch_guard_stop_success = False
            self.touch_guard_edge_pose = None
            self.touch_guard_joint_edge = None
            self.touch_guard_use_joint_edge = use_joint_edge
            self.active_motion_goal = None
            self.active_touch_guard = (arm, guard_name)
            self.ui.post(
                self.ui.log,
                f"Fastech DI0 stop guard armed only for {guard_name}",
            )
        def trajectory_feedback(message):
            feedback = message.feedback
            phase = str(feedback.phase)
            # CartesianPath also emits dense PLAN_PREVIEW feedback before
            # physical execution.  Never use those virtual poses as actual TCP
            # samples for welding control/logging.
            if "PLAN" in phase.upper() or "PREVIEW" in phase.upper():
                return
            self.ui.record_weld_tcp_sample(
                feedback.current_pose,
                progress=feedback.progress,
                waypoint_index=feedback.waypoint_index,
                phase=phase,
            )

        client = self.cartesian_motion_client
        if step.get("hbeam_endpoint_no_collision"):
            client = self.hbeam_endpoint_motion_client
        elif step.get("plate_p1_posture"):
            client = self.plate_p1_cartesian_motion_client
        elif step.get("plate_joint_path"):
            client = self.plate_cartesian_motion_client
        try:
            result = self._send_action_goal_and_wait(
                client,
                goal,
                "Cartesian motion",
                track_active=track_goal or bool(execute_requested),
                on_accepted=(
                    lambda handle: handle.cancel_goal_async()
                    if touch_guarded and self.touch_guard_triggered.is_set()
                    else None
                ),
                feedback_callback=(
                    trajectory_feedback
                    if execute_requested and step.get("record_tcp_trajectory", False)
                    else None
                ),
                **({"result_timeout": 10.0} if step.get("hbeam_plan") and not execute_requested else {}),
            )
            if touch_guarded and self.touch_guard_triggered.is_set():
                if not self.touch_guard_stop_complete.wait(timeout=5.0):
                    return False, f"{guard_name} Fastech DI0 stop confirmation timed out"
                if not self.touch_guard_stop_success:
                    return False, f"{guard_name} Fastech DI0 standstill was not confirmed"
                continue_after_touch = bool(
                    step.get("continue_after_touch", False)
                )
                edge_summary = ""
                if use_joint_edge:
                    try:
                        age_ms = self._resolve_touch_guard_joint_edge(arm, step["planning_group"])
                    except RuntimeError as error:
                        return False, f"{guard_name} stopped by Fastech DI0 · {error} · sequence stopped"
                    edge_summary = f"관절 FK (DI0 수신 시점 기준 {age_ms:.1f} ms) · "
                return continue_after_touch, (
                    f"{guard_name} stopped by Fastech DI0 · "
                    + edge_summary
                    + (
                        "continuing with unguarded weld stages"
                        if continue_after_touch
                        else "sequence stopped"
                    )
                )
            return bool(result.success), result.message
        except (RuntimeError, TimeoutError) as error:
            return False, str(error)
        finally:
            if touch_guarded:
                self.touch_guard_use_joint_edge = False
                if self.active_touch_guard == (arm, guard_name):
                    self.active_touch_guard = None

    def _closest_corrected_joint_target(self, step, target_pose):
        """IK for a corrected named pose that stays near its stored joints: KDL may answer with full-turn shifted joints
        or the flipped wrist (P2 weld_wait 2026-10-15: up to 641 deg away -> no plan). Tries the stored joints, the
        current joints and wrist-turned variants as seeds, wraps full turns to the stored joints and keeps the
        solution with the smallest largest joint change (IK/FK checked by _cleaner_corrected_joint_target)."""
        from construct_robot.core.plate_motion import check_plate_joint_path

        stored = tuple(float(v) for v in step["positions"])
        seeds = [stored]
        current = getattr(self, "latest_joint_positions", {}) or {}
        if all(name in current for name in step["joint_names"]):
            seeds.append(tuple(current[name] for name in step["joint_names"]))
        plate_seed = step.get("plate_ik_seed")
        if plate_seed is not None:
            seeds.append(tuple(plate_seed))
        plate_joint_path = step.get("plate_joint_path")
        if len(stored) == 6 and not plate_joint_path:
            for d4, d6 in ((math.pi, math.pi), (-math.pi, -math.pi), (math.pi, -math.pi), (-math.pi, math.pi)):
                seeds.append(stored[:3] + (stored[3] + d4, -stored[4], stored[5] + d6))
        best, errors = None, []
        rejected_wrist = []

        def candidate_seeds():
            yield from dict.fromkeys(seeds)
            if not plate_joint_path or best is not None:
                return

            # Seed the equivalent wrist configuration for the same Cartesian pose.
            names = list(step["joint_names"])
            j4, j5, j6 = (names.index(f"right_manipulator_joint{i}") for i in (4, 5, 6))
            alternatives = []
            for rejected in rejected_wrist + ([tuple(plate_seed)] if plate_seed is not None else []):
                variant = list(rejected)
                for index in (j4, j6):
                    angle = math.remainder(variant[index] + math.pi, math.tau)
                    variant[index] = nearest_joint_turn(angle, stored[index])
                variant[j5] = -variant[j5]
                try:
                    check_plate_joint_path(names, (stored, variant))
                except ValueError:
                    continue
                alternatives.append(tuple(variant))
            yield from (seed for seed in dict.fromkeys(alternatives) if seed not in seeds)

        for seed in candidate_seeds():
            try:
                solution = self._cleaner_corrected_joint_target(dict(step, positions=seed), target_pose)
            except RuntimeError as error:
                errors.append(str(error))
                continue
            wrapped = tuple(nearest_joint_turn(q, s) for q, s in zip(solution, stored))
            if plate_joint_path:
                try:
                    check_plate_joint_path(step["joint_names"], (stored, wrapped))
                except ValueError as error:
                    rejected_wrist.append(wrapped)
                    errors.append(str(error))
                    continue
                try:
                    valid, _, _ = self.check_state_validity(step["planning_group"], step["joint_names"], wrapped)
                except (ValueError, RuntimeError, TimeoutError) as error:
                    errors.append(str(error))
                    continue
                if not valid:
                    errors.append("MoveIt rejected the resolved flat-plate joint target")
                    continue
            jump = max(abs(q - s) for q, s in zip(wrapped, stored))
            if best is None or jump < best[0]:
                best = (jump, wrapped)
            if plate_joint_path and plate_seed is None:
                break
        if best is None:
            raise RuntimeError("corrected pose IK failed for every seed: " + " · ".join(list(dict.fromkeys(errors))[:3]))
        if not plate_joint_path and best[0] > math.radians(170.0):
            raise RuntimeError(f"corrected pose IK needs a {math.degrees(best[0]):.0f} deg joint change from its "
                               "stored joints; re-teach this pose near its weld attitude")
        return best[1]

    def resolve_hbeam_wait(self, step, initial_joints):
        """Resolve a nearby H-beam WAIT using the endpoint request's collision policy."""
        group = step["planning_group"]
        names = tuple(step["joint_names"])
        hint = tuple(float(initial_joints[name]) for name in names)
        stored = tuple(nearest_joint_turn(value, seed)
                       for value, seed in zip(step["positions"], hint, strict=True))
        flip = list(stored)
        for i, name in enumerate(names):
            if name in ("right_manipulator_joint4", "right_manipulator_joint6"):
                flip[i] = nearest_joint_turn(stored[i] + math.pi, hint[i])
            elif name == "right_manipulator_joint5":
                flip[i] = nearest_joint_turn(-stored[i], hint[i])
        pose = step["tcp_pose"]
        avoid_collisions = not step.get("hbeam_endpoint_no_collision")
        errors = []
        for seed in dict.fromkeys((stored, hint, tuple(flip))):
            try:
                solution = self._cleaner_corrected_joint_target(dict(step, positions=seed), pose, timeout_s=.45,
                                                               avoid_collisions=avoid_collisions)
                q = tuple(nearest_joint_turn(value, origin) for value, origin in zip(solution, stored, strict=True))
                if max(abs(a - b) for a, b in zip(q, stored, strict=True)) > math.radians(170):
                    errors.append("교시와 먼 관절해")
                    continue
                if not avoid_collisions:
                    return q
                valid, contacts, _ = self.check_state_validity(group, names, q)
                if valid:
                    return q
                errors.extend(contacts or ("MoveIt 상태 검사 거절",))
            except (RuntimeError, TimeoutError) as error:
                errors.append(str(error))
        contacts = []
        if avoid_collisions:
            # Name the contacts from a diagnostic solution after checked IK fails.
            try:
                witness = self._cleaner_corrected_joint_target(dict(step, positions=stored), pose,
                                                               timeout_s=.45, avoid_collisions=False)
                _, contacts, _ = self.check_state_validity(group, names, witness)
            except (RuntimeError, TimeoutError):
                pass
        if contacts:
            raise RuntimeError(f"{step['pose_label']} 충돌 · " + " · ".join(contacts[:3]))
        raise RuntimeError(f"{step['pose_label']} 관절해 없음 · " + " · ".join(list(dict.fromkeys(errors))[:3]))

    def _cleaner_corrected_joint_target(self, step, target_pose, *, timeout_s=3.0, avoid_collisions=True):
        """Resolve a shifted cleaner TCP before either preview or execution."""
        if not self.ik_client.wait_for_service(timeout_sec=1.0):
            raise RuntimeError("/compute_ik unavailable for cleaner correction")
        request = GetPositionIK.Request()
        request.ik_request.group_name = step["planning_group"]
        request.ik_request.robot_state.is_diff = True
        request.ik_request.robot_state.joint_state.name = list(step["joint_names"])
        request.ik_request.robot_state.joint_state.position = list(step["positions"])
        request.ik_request.ik_link_name = tip_link_for_group(step["planning_group"])
        request.ik_request.pose_stamped.header.frame_id = "World"
        request.ik_request.pose_stamped.header.stamp = self.get_clock().now().to_msg()
        request.ik_request.pose_stamped.pose = copy.deepcopy(target_pose)
        request.ik_request.avoid_collisions = avoid_collisions
        request.ik_request.timeout = Duration(seconds=timeout_s).to_msg()
        finished = threading.Event()
        outcome = {}

        def ready(future):
            try:
                outcome["response"] = future.result()
            except Exception as error:
                outcome["error"] = error
            finished.set()

        self.ik_client.call_async(request).add_done_callback(ready)
        if not finished.wait(timeout=timeout_s + 1.0):
            raise RuntimeError("/compute_ik timed out for cleaner correction")
        if "error" in outcome:
            raise RuntimeError(f"/compute_ik failed: {outcome['error']}")
        response = outcome["response"]
        if response.error_code.val != 1:
            raise RuntimeError(f"Cleaner correction IK code {response.error_code.val}")
        resolved = dict(zip(
            response.solution.joint_state.name,
            response.solution.joint_state.position,
        ))
        try:
            positions = tuple(resolved[name] for name in step["joint_names"])
        except KeyError as error:
            raise RuntimeError(f"Cleaner correction IK omitted {error}") from error
        actual = self._fk_pose_for_joints(
            step["planning_group"], step["joint_names"], positions,
        )
        error_mm = math.dist(
            _pose_position_tuple(actual), _pose_position_tuple(target_pose)
        ) * 1000.0
        error_deg = math.degrees(quaternion_angular_distance(
            actual.orientation, target_pose.orientation,
        ))
        if error_mm > 2.0 or error_deg > 3.0:
            raise RuntimeError(
                f"Cleaner correction IK/FK error {error_mm:.2f} mm / {error_deg:.2f} deg"
            )
        return positions

    def _call_service(self, client, request, timeout, what):
        """Blocking service call from a worker thread (the node is spun elsewhere); RuntimeError on no answer."""
        if not client.wait_for_service(timeout_sec=2.0):
            raise RuntimeError(f"{what} unavailable")
        finished = threading.Event()
        outcome = {}

        def ready(future):
            try:
                outcome["response"] = future.result()
            except Exception as error:
                outcome["error"] = str(error)
            finished.set()
        client.call_async(request).add_done_callback(ready)
        if not finished.wait(timeout=timeout) or "error" in outcome:
            raise RuntimeError(f"{what} failed: {outcome.get('error', 'timeout')}")
        return outcome["response"]

    def read_allowed_collision_matrix(self):
        """move_group's AllowedCollisionMatrix (no change)."""
        request = GetPlanningScene.Request()
        request.components.components = PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
        acm = self._call_service(self.get_scene_client, request, 5.0, "/get_planning_scene").scene.allowed_collision_matrix
        if not list(acm.entry_names):
            raise RuntimeError("move_group returned an empty allowed collision matrix")
        return acm

    def apply_allowed_collision_matrix(self, acm):
        """Replace move_group's AllowedCollisionMatrix (a full matrix, see core.collision_matrix)."""
        scene = PlanningScene()
        scene.is_diff = True
        scene.allowed_collision_matrix = acm
        request = ApplyPlanningScene.Request()
        request.scene = scene
        if not self._call_service(self.apply_scene_client, request, 10.0, "/apply_planning_scene").success:
            raise RuntimeError("move_group refused the allowed collision matrix")

    @staticmethod
    def _state_validity_request(planning_group, joint_names, positions):
        request = GetStateValidity.Request()
        request.group_name = planning_group
        request.robot_state.is_diff = True
        if joint_names is not None:
            request.robot_state.joint_state.name = list(joint_names)
            request.robot_state.joint_state.position = [float(v) for v in positions]
        return request

    @staticmethod
    def _state_validity_report(response):
        pairs = {}
        for contact in response.contacts:
            key = (str(contact.contact_body_1), str(contact.contact_body_2))
            pairs[key] = max(pairs.get(key, 0.0), float(contact.depth))
        return (bool(response.valid), [f"{a} <-> {b} {depth * 1e3:.1f} mm" for (a, b), depth in pairs.items()],
                list(pairs))

    def check_state_validity(self, planning_group, joint_names=None, positions=None, timeout=5.0):
        """Read MoveIt's state validity and contact pairs without sending motion."""
        request = WeldGuiNode._state_validity_request(planning_group, joint_names, positions)
        response = self._call_service(self.state_validity_client, request, timeout, "/check_state_validity")
        return WeldGuiNode._state_validity_report(response)

    def _check_blend_samples(self, planning_group, names, states):
        client = self.state_validity_client
        if not client.wait_for_service(timeout_sec=2.0):
            return "/check_state_validity unavailable"
        for offset in range(0, len(states), 8):
            if getattr(self.ui, "sequence_stop_requested", False):
                return "STOP"
            batch = states[offset:offset + 8]
            pending = [client.call_async(self._state_validity_request(planning_group, names, q)) for q in batch]
            deadline = time.monotonic() + 2.0
            for index, future in enumerate(pending, offset):
                response = wait_for_future(future, max(0., deadline - time.monotonic()), "/check_state_validity")
                if not response.valid:
                    _, contacts, _ = self._state_validity_report(response)
                    return f"sample {index}/{len(states)} in collision: " + (", ".join(contacts) or "invalid state")
        return ""

    def plan_hbeam_joint_transfer(self, step, start, check):
        """Plan a named transfer from measured joints or the preceding planned endpoint."""
        group, names, target = step["planning_group"], step["joint_names"], step["positions"]
        if len(names) != 6 or set(names) != ARM_JOINT_NAMES["right"] or not np.isfinite(target).all():
            raise ValueError("H형강 이동에 유효한 오른팔 관절값 6개가 필요합니다.")
        if step.get("tcp_pose") is not None:
            self.validate_named_pose_recall(step["pose_name"], group, names, target, step["tcp_pose"])
        goal = MoveGroup.Goal()
        if step.get("hbeam_endpoint_no_collision"):
            # This matrix belongs to the plan-only goal. The live scene never changes.
            scene = goal.planning_options.planning_scene_diff
            scene.is_diff = scene.robot_state.is_diff = True
            scene.allowed_collision_matrix = acm_allowing_everything(self.read_allowed_collision_matrix())
        else:
            valid, contacts, _ = self.check_state_validity(group, names, target, timeout=1.0)
            if not valid:
                raise RuntimeError("목표 자세 충돌 · " + (" · ".join(contacts[:3]) or "MoveIt 상태 검사 거절"))
        goal.request = named_joint_motion_request(group, names, target, step["velocity_scale"],
                                                  attempts=1, planning_time=1.0)
        state = goal.request.start_state.joint_state
        state.name = list(names)
        state.position = [float(start[name]) for name in names]
        goal.planning_options.plan_only = True
        check()
        result = self._send_action_goal_and_wait(self.move_group_client, goal, "H-beam joint plan", result_timeout=3.0)
        if result.error_code.val in (MoveItErrorCodes.PLANNING_FAILED, MoveItErrorCodes.TIMED_OUT):
            check()
            goal.request.num_planning_attempts = 5
            goal.request.allowed_planning_time = 5.0
            result = self._send_action_goal_and_wait(self.move_group_client, goal, "H-beam joint plan", result_timeout=8.0)
        trajectory = result.planned_trajectory
        joints = trajectory.joint_trajectory
        if result.error_code.val != MoveItErrorCodes.SUCCESS or not joints.points or set(joints.joint_names) != set(names):
            raise RuntimeError(f"MoveIt 경로 계산 실패 · code {result.error_code.val}")
        start_error = max(abs(start[name] - value)
                          for name, value in zip(joints.joint_names, joints.points[0].positions, strict=True))
        if start_error > self.BLEND_START_TOLERANCE_RAD:
            raise RuntimeError("계획의 시작 관절값이 지정한 자세와 다릅니다.")
        return trajectory

    def require_hbeam_plan_start(self, names, positions):
        with self.measured_joint_snapshot_lock:
            snapshot = self.measured_joint_snapshots.get("right")
        if (not snapshot or time.monotonic() - snapshot["received_monotonic"]
                > .001 * float(self.get_parameter("teaching_joint_state_max_age_ms").value)):
            raise RuntimeError("실행 전 오른팔의 최신 관절값을 확인할 수 없습니다.")
        actual = snapshot["positions"]
        if any(name not in actual or not math.isfinite(actual[name]) or abs(actual[name] - value)
               > self.BLEND_START_TOLERANCE_RAD for name, value in zip(names, positions, strict=True)):
            raise RuntimeError("계획 시작점에서 로봇 자세가 바뀌었습니다. 다시 계획하세요.")

    def run_sequence_named_pose(self, step, execute_requested):
        """Plan or plan-and-execute one taught joint pose."""
        approved = step.get("hbeam_joint_plan") if execute_requested else None
        if approved is None and step.get("resolve_tcp_from_joints"):
            try:
                step = dict(step)
                step["tcp_pose"] = self._fk_pose_for_joints(
                    step["planning_group"], step["joint_names"], step["positions"]
                )
            except (RuntimeError, ValueError) as error:
                return False, f"Cleaner teaching FK failed: {error}"
        if step.get("resolve_target_tcp_ik"):
            try:
                positions = self._closest_corrected_joint_target(step, step["tcp_pose"])
                step = dict(step, positions=positions)
            except (RuntimeError, ValueError) as error:
                return False, f"Corrected named pose IK failed: {error}"
        if approved is None:
            try:
                self.validate_named_pose_recall(
                    step.get("pose_name"), step["planning_group"],
                    step["joint_names"], step["positions"], step.get("tcp_pose"))
            except (RuntimeError, ValueError, TransformException) as error:
                return False, f"Named pose recall blocked: {error}"
        tcp_target = bool(
            not step.get("use_joint_planning", False)
            and step.get("pose_name") in TCP_POSE_TEACHING_POSES
            and pose_is_valid(step.get("tcp_pose"))
        )
        if tcp_target:
            try:
                current_tcp = self._path_start_tcp_pose(step["planning_group"])
                points = named_tcp_linear_waypoints(
                    current_tcp, step["tcp_pose"]
                )
            except (TransformException, ValueError) as error:
                return False, f"Named TCP linear path failed: {error}"
            return self.run_sequence_cartesian_motion(
                {
                    "planning_group": step["planning_group"],
                    "interpolation_step": 0.005,
                    "velocity_scale": step["velocity_scale"],
                    "tcp_speed_m_s": float(
                        step.get("tcp_speed_m_s", 0.0)
                    ),
                    "points": points,
                    "path_kind": f"{step['pose_label']} TCP linear",
                    "touch_guard": bool(step.get("touch_guard", True)),
                    "continue_after_touch": bool(
                        step.get("continue_after_touch", False)
                    ),
                    "allow_initial_touch_motion": True,
                },
                execute_requested,
            )
        goal = MoveGroup.Goal()
        goal.request = named_joint_motion_request(
            step["planning_group"], step["joint_names"], step["positions"], step["velocity_scale"],
            attempts=int(step.get("planning_attempts", 5)), planning_time=float(step.get("planning_time", 5.0)),
        )
        if bounds := step.get("plate_scan_wrist_bounds"):
            from construct_robot.core.plate_motion import PLATE_WRIST_JOINT

            lower, upper = bounds
            tolerance = (upper - lower) / 2.0
            goal.request.path_constraints.joint_constraints = [JointConstraint(
                joint_name=PLATE_WRIST_JOINT, position=(lower + upper) / 2.0,
                tolerance_above=tolerance, tolerance_below=tolerance, weight=1.0,
            )]
        goal.planning_options.look_around = False
        goal.planning_options.replan = False
        touch_guarded = bool(
            execute_requested
            and step.get("pose_name") != "weld_goal_wait"
            and (
                step.get("touch_guard", False)
                or step.get("pose_name") in TOUCH_GUARDED_TEACHING_POSES
            )
        )
        if execute_requested and step.get("pose_name") == "weld_goal_wait":
            self.ui.post(
                self.ui.log,
                "GOAL WAIT retract · Fastech touch guard disabled; "
                "DI contact will not cancel this motion",
            )
        # Ruckig smoothing caps jerk without the request's scale and stretches
        # OMPL joint moves ~3x; plan first, then time the line to the % setting.
        retime_joint_line = bool(
            execute_requested and step.get("use_joint_planning", False) and not touch_guarded
        )
        bounded = bool(step.get("plate_joint_path"))
        goal.planning_options.plan_only = bounded or retime_joint_line or not bool(execute_requested)
        if retime_joint_line:
            return self._plan_and_execute_joint_line(step, goal)
        arm = step["planning_group"].removesuffix("_manipulator")
        if touch_guarded:
            if self.node_touch_input_states.get(arm) is None:
                return False, (
                    "Fastech DI0 is unavailable; guarded named motion was not started"
                )
            if self.node_touch_input_states.get(arm):
                self.ui.post(
                    self.ui.log,
                    f"{step['pose_label']} starts while Fastech DI0 is ON · "
                    "allowed for contact retraction; guard waits for a new rising edge",
                )
            self.touch_guard_triggered.clear()
            self.touch_guard_stop_complete.clear()
            self.touch_guard_stop_success = False
            self.active_touch_guard = (arm, step["pose_name"])
            self.ui.post(
                self.ui.log,
                f"Fastech DI0 stop guard armed for {step['pose_label']} approach",
            )
        try:
            if approved is not None:
                joints = approved.joint_trajectory
                self.require_hbeam_plan_start(joints.joint_names, joints.points[0].positions)
                if self.node_touch_input_states.get(arm) is not False:
                    return False, "Fastech DI0 접촉 · 대기 자세 이동 중단"
                execute = ExecuteTrajectory.Goal()
                execute.trajectory = approved
                result = self._send_action_goal_and_wait(
                    self.execute_trajectory_client, execute, step["pose_label"],
                    on_accepted=lambda handle: handle.cancel_goal_async() if self.touch_guard_triggered.is_set() else None)
            elif bounded and execute_requested:
                report = self._plan_and_execute_joint_line(step, goal, touch_guarded=touch_guarded)
                if not (touch_guarded and self.touch_guard_triggered.is_set()):
                    return report
            else:
                result = self._send_action_goal_and_wait(
                    self.move_group_client,
                    goal,
                    "MoveGroup",
                    on_accepted=(
                        lambda handle: handle.cancel_goal_async()
                        if touch_guarded and self.touch_guard_triggered.is_set()
                        else None
                    ),
                )
            if touch_guarded and self.touch_guard_triggered.is_set():
                if not self.touch_guard_stop_complete.wait(timeout=5.0):
                    return False, "Fastech DI0 stop confirmation timed out"
                if not self.touch_guard_stop_success:
                    return False, "Fastech DI0 standstill was not confirmed"
                continue_after_touch = bool(
                    step.get("continue_after_touch", False)
                )
                return continue_after_touch, (
                    f"{step['pose_label']} stopped by Fastech DI0 · "
                    + (
                        "continuing sequence"
                        if continue_after_touch
                        else "sequence stopped"
                    )
                )
            success = result.error_code.val == 1
            if success and not execute_requested:
                self._check_plate_joint_plan(step, result.planned_trajectory.joint_trajectory)
                display = DisplayTrajectory()
                display.trajectory_start = result.trajectory_start
                display.trajectory.append(result.planned_trajectory)
                self.display_trajectory_publisher.publish(display)
            return success, (
                f"{step['pose_label']} "
                f"{'reached' if execute_requested else 'planned in RViz'} · "
                "stored joint state"
                if success
                else f"MoveIt code {result.error_code.val}"
            )
        except (RuntimeError, TimeoutError, ValueError) as error:
            return False, str(error)
        finally:
            if touch_guarded and self.active_touch_guard == (
                arm, step["pose_name"]
            ):
                self.active_touch_guard = None

    def _moveit_joint_limits(self, joint_names):
        cache = self.__dict__.setdefault("_moveit_joint_limits_cache", {})
        if not cache:
            from ament_index_python.packages import get_package_share_directory
            import yaml
            path = os.path.join(get_package_share_directory("construct_moveit_config"),
                                "config", "joint_limits.yaml")
            with open(path, encoding="utf-8") as stream:
                cache.update((yaml.safe_load(stream) or {}).get("joint_limits", {}))
        limits = []
        for name in joint_names:
            entry = cache.get(name, {})
            limits.append({
                "velocity": float(entry["max_velocity"]),
                "acceleration": float(entry["max_acceleration"]),
                "jerk": float(entry["max_jerk"]),
            })
        return limits

    def _check_plate_joint_plan(self, step, trajectory):
        if step.get("plate_joint_path"):
            from construct_robot.core.plate_motion import check_plate_joint_path

            check_plate_joint_path(trajectory.joint_names, [point.positions for point in trajectory.points])

    def _plan_and_execute_joint_line(self, step, goal, *, touch_guarded=False):
        """Plan the joint goal with MoveIt, then execute it at the step's speed."""
        label = step["pose_label"]
        try:
            result = self._send_action_goal_and_wait(self.move_group_client, goal, "MoveGroup")
        except (RuntimeError, TimeoutError) as error:
            return False, str(error)
        if result.error_code.val != 1:
            return False, f"MoveIt code {result.error_code.val}"
        trajectory = copy.deepcopy(result.planned_trajectory)
        joint_trajectory = trajectory.joint_trajectory
        try:
            self._check_plate_joint_plan(step, joint_trajectory)
        except ValueError as error:
            return False, str(error)
        if touch_guarded and self.touch_guard_triggered.is_set():
            return False, f"{label} canceled by the touch guard"
        note = "planner timing"
        try:
            retimed = straight_joint_retime(
                [list(point.positions) for point in joint_trajectory.points],
                self._moveit_joint_limits(joint_trajectory.joint_names),
                float(step["velocity_scale"]),
            )
        except (KeyError, OSError, ValueError, TypeError) as error:
            retimed = None
            note = f"planner timing (joint limits unavailable: {error})"
        if retimed is not None:
            times, positions, velocities, accelerations = retimed
            joint_trajectory.points = []
            for stamp, q, dq, ddq in zip(times, positions, velocities, accelerations):
                point = JointTrajectoryPoint()
                point.positions = [float(value) for value in q]
                point.velocities = [float(value) for value in dq]
                point.accelerations = [float(value) for value in ddq]
                point.time_from_start = Duration(seconds=float(stamp)).to_msg()
                joint_trajectory.points.append(point)
            note = f"{float(times[-1]):.2f}s at {round(step['velocity_scale'] * 100)}% joint limits"
        execute = ExecuteTrajectory.Goal()
        execute.trajectory = trajectory
        try:
            options = {"on_accepted": lambda handle: handle.cancel_goal_async()
                       if self.touch_guard_triggered.is_set() else None} if touch_guarded else {}
            outcome = self._send_action_goal_and_wait(
                self.execute_trajectory_client, execute, f"{label} joint move", **options)
        except (RuntimeError, TimeoutError) as error:
            return False, str(error)
        if outcome.error_code.val != 1:
            return False, f"{label} execution failed · MoveIt code {outcome.error_code.val}"
        return True, f"{label} reached · stored joint state · {note}"

    BLEND_CHECK_STEP_RAD = math.radians(2.0)    # collision-check spacing along a blended move (any joint)
    BLEND_START_TOLERANCE_RAD = 0.005           # the robot must still be at the path start when it is sent

    def run_blended_joint_path(self, planning_group, joint_names, targets, velocity_scale, label):
        """One joint move from where the arm is now through targets[:-1] to targets[-1] without stopping
        (core.joint_via_blend). (True, text) when executed, (False, text) when the motion failed, (None, why) when it
        was not started (no measured joints, a sample in collision / past a joint limit, ...): the caller moves the
        postures one by one instead. Every sample is checked with /check_state_validity before anything moves."""
        from construct_robot.core.joint_via_blend import BlendedJointPath
        arm = planning_group.removesuffix("_manipulator")
        names = list(joint_names)

        def measured():
            with self.measured_joint_snapshot_lock:
                snapshot = self.measured_joint_snapshots.get(arm)
                positions = dict(snapshot["positions"]) if snapshot else {}
            if any(positions.get(name) is None for name in names):
                return None
            return np.asarray([positions[name] for name in names], float)
        start = measured()
        if start is None:
            return None, "no measured joints of the arm"
        try:
            path = BlendedJointPath([start, *targets], self._moveit_joint_limits(names), float(velocity_scale))
        except (KeyError, OSError, ValueError, TypeError) as error:
            return None, f"blend not possible: {error}"
        if len(path.waypoints) < 3:
            return None, "only one posture to go to"
        states = path.check_positions(self.BLEND_CHECK_STEP_RAD)
        checked_at = time.monotonic()
        limit = 2.0 * math.pi - 0.01
        if np.any(np.abs(states) > limit):
            return None, "blended joint path past a joint limit"
        try:
            error = self._check_blend_samples(planning_group, names, states)
        except (RuntimeError, TimeoutError) as failure:
            return None, f"collision check unavailable: {failure}"
        if error:
            return None, error
        if getattr(self.ui, "sequence_stop_requested", False):
            return False, "STOP"
        checked_s = time.monotonic() - checked_at
        now = measured()
        if now is None or float(np.max(np.abs(now - start))) > self.BLEND_START_TOLERANCE_RAD:
            return None, "the arm moved while the path was checked"
        times, positions, velocities, accelerations = path.sample()
        trajectory = RobotTrajectory()
        trajectory.joint_trajectory.joint_names = names
        for stamp, q, dq, ddq in zip(times, positions, velocities, accelerations):
            point = JointTrajectoryPoint()
            point.positions = [float(value) for value in q]
            point.velocities = [float(value) for value in dq]
            point.accelerations = [float(value) for value in ddq]
            point.time_from_start = Duration(seconds=float(stamp)).to_msg()
            trajectory.joint_trajectory.points.append(point)
        execute = ExecuteTrajectory.Goal()
        execute.trajectory = trajectory
        misses = ", ".join(f"{math.degrees(m):.1f}" for m in path.corner_miss_rad())
        self.ui.post(self.ui.log, f"{label} · blended joint move through {len(path.waypoints) - 2} posture(s) without "
                                  f"stopping · {path.duration:.1f}s at {round(float(velocity_scale) * 100)}% joint "
                                  f"limits · {len(states)} samples collision-free ({checked_s:.2f}s) · via postures passed within "
                                  f"{misses} deg")
        try:
            outcome = self._send_action_goal_and_wait(self.execute_trajectory_client, execute, f"{label} blended move")
        except (RuntimeError, TimeoutError) as error:
            return False, str(error)
        if outcome.error_code.val != 1:
            return False, f"{label} execution failed · MoveIt code {outcome.error_code.val}"
        return True, f"{label} reached · blended joint move {path.duration:.1f}s"

    def run_sequence_head_motion(self, step, execute_requested):
        """Move J the head to target joint1/joint2 angles (no MoveIt plan)."""
        if not execute_requested:
            return True, (
                "Head move planned · target "
                f"({math.degrees(step['joint1_rad']):.1f}°, "
                f"{math.degrees(step['joint2_rad']):.1f}°)"
            )
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(HEAD_JOINT_NAME_ORDER)
        point = JointTrajectoryPoint()
        point.positions = [
            float(step["joint1_rad"]),
            float(step["joint2_rad"]),
        ]
        duration = max(0.1, float(step.get("duration", 2.0)))
        point.time_from_start.sec = int(duration)
        point.time_from_start.nanosec = int(
            round((duration - int(duration)) * 1e9)
        )
        goal.trajectory.points = [point]
        try:
            result = self._send_action_goal_and_wait(
                self.joint_trajectory_clients["head"],
                goal,
                "Head motion",
            )
            success = result.error_code == FollowJointTrajectory.Result.SUCCESSFUL
            return success, (
                "Head reached target joint angles"
                if success
                else f"Head motion failed: {result.error_string or result.error_code}"
            )
        except (RuntimeError, TimeoutError) as error:
            return False, str(error)

    def run_sequence_dual_arm_pose(self, step, execute_requested):
        """Plan both arms together as one collision-checked dual_arm target."""
        names = tuple(step["joint_names"])
        positions = tuple(step["positions"])
        expected = {
            f"{arm}_manipulator_joint{index}"
            for arm in ("left", "right") for index in range(1, 7)
        }
        if (step.get("planning_group") != "dual_arm" or len(names) != 12
                or set(names) != expected or len(positions) != 12
                or not all(math.isfinite(value) for value in positions)):
            return False, "Dual-arm target must contain 12 finite named joints"
        goal = MoveGroup.Goal()
        goal.request.group_name = "dual_arm"
        goal.request.num_planning_attempts = 5
        goal.request.allowed_planning_time = 8.0
        goal.request.start_state.is_diff = True
        goal.request.max_velocity_scaling_factor = step["velocity_scale"]
        goal.request.max_acceleration_scaling_factor = step["velocity_scale"]
        constraints = Constraints()
        for name, position in zip(names, positions):
            constraint = JointConstraint()
            constraint.joint_name = name
            constraint.position = float(position)
            constraint.tolerance_above = 0.001
            constraint.tolerance_below = 0.001
            constraint.weight = 1.0
            constraints.joint_constraints.append(constraint)
        goal.request.goal_constraints.append(constraints)
        goal.planning_options.plan_only = not bool(execute_requested)
        goal.planning_options.look_around = False
        goal.planning_options.replan = False
        try:
            result = self._send_action_goal_and_wait(
                self.move_group_client, goal, "Dual-arm pose",
            )
            if result.error_code.val != 1:
                return False, f"Dual-arm MoveIt code {result.error_code.val}"
            if not execute_requested:
                display = DisplayTrajectory()
                display.trajectory_start = result.trajectory_start
                display.trajectory.append(result.planned_trajectory)
                self.display_trajectory_publisher.publish(display)
            return True, f"{step['pose_label']} {'reached' if execute_requested else 'planned'}"
        except (RuntimeError, TimeoutError) as error:
            return False, str(error)

    def run_sequence_spray_motion(self, step, execute_requested):
        """Resolve the taught left-arm center with FK for identical plan/run geometry."""
        try:
            center = self._fk_pose_for_joints(
                "left_manipulator", step["joint_names"], step["positions"],
            )
            if step["spray_kind"] == "line":
                points = straight_waypoints(
                    center, step["distance_m"], 2, "x", "world",
                )
            elif step["spray_kind"] == "circle":
                points = circle_waypoints(
                    center, step["radius_m"], step["unique_points"],
                    step["closed"], step["face_center"], "x",
                )
            else:
                raise ValueError("Unknown spray motion")
            motion = dict(
                planning_group="left_manipulator", points=points,
                interpolation_step=0.005,
                velocity_scale=step["velocity_scale"],
                tcp_speed_m_s=0.0, path_kind=step["path_kind"],
                touch_guard=False,
            )
            return self.run_sequence_cartesian_motion(motion, execute_requested)
        except (RuntimeError, ValueError, TransformException) as error:
            return False, f"Spray path generation failed: {error}"

    def run_sequence_planned_trajectory(self, step, execute_requested):
        """Preview or execute trajectories captured from RViz without replanning."""
        display = DisplayTrajectory()
        display.model_id = step.get("model_id", "")
        display.trajectory_start = copy.deepcopy(step["trajectory_start"])
        display.trajectory = copy.deepcopy(step["trajectories"])
        if not execute_requested:
            self.display_trajectory_publisher.publish(display)
            return True, (
                f"stored RViz plan previewed · "
                f"{len(display.trajectory)} trajectory(s)"
            )
        for index, trajectory in enumerate(display.trajectory, start=1):
            goal = ExecuteTrajectory.Goal()
            goal.trajectory = copy.deepcopy(trajectory)
            try:
                result = self._send_action_goal_and_wait(
                    self.execute_trajectory_client,
                    goal,
                    f"RViz trajectory {index}",
                )
            except (RuntimeError, TimeoutError) as error:
                return False, str(error)
            if result.error_code.val != 1:
                return False, (
                    f"RViz trajectory {index} failed · "
                    f"MoveIt code {result.error_code.val}"
                )
        return True, (
            f"executed exact stored RViz plan · "
            f"{len(display.trajectory)} trajectory(s)"
        )

    def _cartesian_feedback_received(self, message):
        feedback = message.feedback
        self.ui.post(
            self.ui.progress,
            feedback.progress,
            feedback.waypoint_index,
            feedback.current_pose,
            feedback.phase,
        )

    def _cartesian_goal_response(self, future):
        try:
            self.active_motion_goal = future.result()
        except Exception as error:
            self.active_motion_goal = None
            self.ui.post(self.ui.error, str(error))
            return
        if not self.active_motion_goal.accepted:
            self.active_motion_goal = None
            self.ui.post(self.ui.error, "Action goal rejected")
            return
        operation = (
            "approved trajectory execution"
            if self.request_execution
            else "MoveIt plan preview"
        )
        self.ui.post(self.ui.log, f"Action accepted · {operation}")
        result = self.active_motion_goal.get_result_async()
        result.add_done_callback(
            lambda completed, handle=self.active_motion_goal: (
                self._cartesian_result_received(completed, handle)
            )
        )

    def _cartesian_result_received(self, future, goal_handle=None):
        if (
            goal_handle is not None
            and goal_handle is not self.active_motion_goal
        ):
            self.ui.post(
                self.ui.log,
                "Ignored completion from a superseded Cartesian goal",
            )
            return
        result = future.result().result
        if goal_handle is self.active_motion_goal:
            self.active_motion_goal = None
        if result.success:
            self.ui.post(
                self.ui.finish,
                f"SUCCESS · {len(result.sampled_path)} samples · "
                f"{result.message}",
                self.request_execution,
            )
        elif self.active_touch_probe is not None:
            self.ui.post(
                self.ui.log,
                f"Expected probe trajectory interruption · {result.message}",
            )
        else:
            self.ui.post(self.ui.error, result.message)

    def cancel_active_motion(self):
        sensing_test = getattr(self, "precision_sensing_test", None)
        if sensing_test is not None:
            sensing_test.cancel()
        lock = self.__dict__.setdefault("_motion_action_lock", threading.Lock())
        with lock:
            calls = tuple(getattr(self, "_motion_action_calls", ()))
        for call in calls:
            call.cancel()
        handle = self.active_motion_goal
        if handle is not None and not any(call.handle is handle for call in calls):
            handle.cancel_goal_async()
        if calls or handle is not None:
            self.ui.post(self.ui.log, "Cancel requested")
