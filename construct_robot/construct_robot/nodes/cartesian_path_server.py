import copy
import math
import time
import threading

import rclpy
from geometry_msgs.msg import Point, Pose, PoseArray
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.msg import DisplayTrajectory, RobotState
from moveit_msgs.srv import GetCartesianPath, GetPositionFK, GetPositionIK
from trajectory_msgs.msg import JointTrajectoryPoint
from rcl_interfaces.srv import GetParameters
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from visualization_msgs.msg import Marker, MarkerArray

from construct_msgs.action import CartesianPath
from construct_robot.nodes.action_call import ActionCall, wait_for_future
from construct_robot.nodes.robot_model import (
    PATH_DEVIATION_LIMIT_MM,
    PATH_ORIENTATION_LIMIT_DEG,
    describe_fidelity,
    fetch_robot_description,
    planning_frame_chain,
    verify_path_fidelity,
)
from construct_robot.core.cartesian_path_common import (
    PLANNING_GROUP_TIPS,
    cartesian_path_length,
    pose_is_valid,
    resample_uniform_progress,
    retime_trajectory_constant_velocity,
    tcp_progress,
    scale_trajectory_speed,
    scale_trajectory_to_tcp_speed,
    slerp_quaternion,
    tip_link_for_group,
    trajectory_duration_seconds,
)
from construct_robot.core.trajectory_limits import (SERVO_LAG_REALIZED_TOLERANCE, SERVO_LAG_TAU_PER_JOINT_S,
                                                   SHORT_PATH_MAX_LENGTH_M, SHORT_PATH_START_OFFSET_MAX_M,
                                                   joint_spline_peaks,
                                                   limit_trajectory_derivatives, servo_lag_check, servo_lag_lead,
                                                   MAX_WEAVE_ACCELERATION_FACTOR, smoothstep_knot_path,
                                                   speed_up_to_duration)


PLANNING_TIMEOUT = 30.0
EXECUTION_TIMEOUT = 120.0
LINEAR_TCP_RAMP_DURATION_S = 1.0
HBEAM_ENDPOINT_ACTION = "cartesian_path_hbeam_endpoint"


def weave_acceleration_factor(request):
    """The request's dwell-leg acceleration factor; 0 (unset, older clients) means 1 = joint limits as configured."""
    factor = float(getattr(request, "weave_acceleration_factor", 0.0) or 1.0)
    if not math.isfinite(factor) or not 1.0 <= factor <= MAX_WEAVE_ACCELERATION_FACTOR:
        raise ValueError(f"weave_acceleration_factor must be 0 or 1..{MAX_WEAVE_ACCELERATION_FACTOR:g}")
    return factor


def interpolate_pose(start: Pose, goal: Pose, ratio: float) -> Pose:
    """Linearly interpolate position and SLERP the TCP orientation."""
    pose = Pose()
    pose.position.x = start.position.x + (goal.position.x - start.position.x) * ratio
    pose.position.y = start.position.y + (goal.position.y - start.position.y) * ratio
    pose.position.z = start.position.z + (goal.position.z - start.position.z) * ratio

    quaternion = slerp_quaternion(
        start.orientation, goal.orientation, ratio
    )
    (
        pose.orientation.x,
        pose.orientation.y,
        pose.orientation.z,
        pose.orientation.w,
    ) = quaternion
    return pose


def rotate_vector(quaternion, vector):
    """Rotate a 3-vector by a normalized geometry_msgs Quaternion."""
    qx, qy, qz, qw = (
        quaternion.x,
        quaternion.y,
        quaternion.z,
        quaternion.w,
    )
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-12:
        qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0
    else:
        qx, qy, qz, qw = (qx / norm, qy / norm, qz / norm, qw / norm)
    vx, vy, vz = vector
    # q * v * conjugate(q)
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + qw * tx + qy * tz - qz * ty,
        vy + qw * ty + qz * tx - qx * tz,
        vz + qw * tz + qx * ty - qy * tx,
    )


def make_weld_visualization(waypoints, frame, stamp):
    """Build compact RViz 6D-pose markers and corresponding PoseArray."""
    pose_array = PoseArray()
    pose_array.header.frame_id = frame
    pose_array.header.stamp = stamp
    pose_array.poses = list(waypoints)

    markers = MarkerArray()
    delete = Marker()
    delete.action = Marker.DELETEALL
    markers.markers.append(delete)

    if waypoints:
        line = Marker()
        line.header.frame_id = frame
        line.header.stamp = stamp
        line.ns = "weld_seam"
        line.id = 0
        line.type = Marker.LINE_STRIP
        line.action = Marker.ADD
        line.scale.x = 0.006
        line.color.r = 1.0
        line.color.g = 0.05
        line.color.b = 0.02
        line.color.a = 1.0
        line.points = [pose.position for pose in waypoints]
        markers.markers.append(line)

    for index, pose in enumerate(waypoints):
        point = Marker()
        point.header.frame_id = frame
        point.header.stamp = stamp
        point.ns = "weld_points"
        point.id = index + 1
        point.type = Marker.SPHERE
        point.action = Marker.ADD
        point.pose = pose
        point.scale.x = point.scale.y = point.scale.z = 0.025
        point.color.r, point.color.g, point.color.b, point.color.a = 1.0, 0.75, 0.0, 1.0
        markers.markers.append(point)

        axes = (
            ("weld_frame_x", (1.0, 0.0, 0.0), (1.0, 0.05, 0.05)),
            ("weld_frame_y", (0.0, 1.0, 0.0), (0.05, 1.0, 0.05)),
            ("weld_frame_z", (0.0, 0.0, 1.0), (0.05, 0.25, 1.0)),
        )
        for namespace, local_axis, color in axes:
            direction = rotate_vector(pose.orientation, local_axis)
            arrow = Marker()
            arrow.header.frame_id = frame
            arrow.header.stamp = stamp
            arrow.ns = namespace
            arrow.id = index + 1
            arrow.type = Marker.ARROW
            arrow.action = Marker.ADD
            arrow.points = [
                Point(x=pose.position.x, y=pose.position.y, z=pose.position.z),
                Point(
                    x=pose.position.x + 0.08 * direction[0],
                    y=pose.position.y + 0.08 * direction[1],
                    z=pose.position.z + 0.08 * direction[2],
                ),
            ]
            arrow.scale.x, arrow.scale.y, arrow.scale.z = (
                0.008,
                0.016,
                0.024,
            )
            arrow.color.r, arrow.color.g, arrow.color.b = color
            arrow.color.a = 1.0
            markers.markers.append(arrow)

        label = Marker()
        label.header.frame_id = frame
        label.header.stamp = stamp
        label.ns = "weld_labels"
        label.id = index + 1
        label.type = Marker.TEXT_VIEW_FACING
        label.action = Marker.ADD
        label.pose.position.x = pose.position.x
        label.pose.position.y = pose.position.y
        label.pose.position.z = pose.position.z + 0.06
        label.pose.orientation.w = 1.0
        label.scale.z = 0.05
        label.color.r = label.color.g = label.color.b = label.color.a = 1.0
        label.text = f"W{index + 1}"
        markers.markers.append(label)
    return markers, pose_array


class CartesianPathActionServer(Node):
    """Visualize, plan, and optionally execute Cartesian paths."""

    def __init__(self) -> None:
        super().__init__("cartesian_path_action_server")
        self.declare_parameter("use_moveit", False)
        self.declare_parameter("execute_motion", True)
        self.declare_parameter("planning_frame", "World")
        # Every complete plan is checked against the requested Cartesian path
        # (see construct_robot.core.path_fidelity); disable only to diagnose.
        self.declare_parameter("path_fidelity_check", True)
        # dwell (weave) paths: lead the JTC command by the measured RB Servo-J lag so the robot reaches the planned
        # peaks and holds them: one value or one per joint (joint1..6) [s]; [0.0] = off
        self.declare_parameter("hold_path_servo_lag_s", list(SERVO_LAG_TAU_PER_JOINT_S))
        self.declare_parameter("path_deviation_limit_mm", PATH_DEVIATION_LIMIT_MM)
        self.declare_parameter("path_orientation_limit_deg", PATH_ORIENTATION_LIMIT_DEG)
        self._approved_plan_lock = threading.Lock()
        self._approved_plans = {}
        self._execute_handle_lock = threading.Lock()
        self._execute_calls = {}
        self._canceled_execute_goals = set()
        callback_group = ReentrantCallbackGroup()
        marker_qos = QoSProfile(
            depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL
        )
        self._marker_publisher = self.create_publisher(
            MarkerArray, "weld_path_markers", marker_qos
        )
        self._pose_publisher = self.create_publisher(
            PoseArray, "weld_6d_poses", marker_qos
        )
        self._display_publisher = self.create_publisher(
            DisplayTrajectory, "/display_planned_path", marker_qos
        )
        self._cartesian_client = self.create_client(
            GetCartesianPath,
            "/compute_cartesian_path",
            callback_group=callback_group,
        )
        self._ik_client = self.create_client(GetPositionIK, "/compute_ik", callback_group=callback_group)
        self._fk_client = self.create_client(GetPositionFK, "/compute_fk", callback_group=callback_group)
        self._execute_client = ActionClient(
            self,
            ExecuteTrajectory,
            "/execute_trajectory",
            callback_group=callback_group,
        )
        self._server = ActionServer(
            self,
            CartesianPath,
            "cartesian_path",
            execute_callback=self.execute_callback,
            goal_callback=self.goal_callback,
            cancel_callback=self.cancel_callback,
            callback_group=callback_group,
        )
        self._plate_server = ActionServer(
            self, CartesianPath, "cartesian_path_plate",
            execute_callback=lambda handle: self.execute_callback(handle, plate_joint_path=True),
            goal_callback=self.goal_callback, cancel_callback=self.cancel_callback, callback_group=callback_group,
        )
        self._plate_p1_server = ActionServer(
            self, CartesianPath, "cartesian_path_plate_p1",
            execute_callback=lambda handle: self.execute_callback(handle, plate_joint_path=True),
            goal_callback=self.goal_callback, cancel_callback=self.cancel_callback, callback_group=callback_group,
        )
        self._hbeam_endpoint_server = ActionServer(
            self, CartesianPath, HBEAM_ENDPOINT_ACTION,
            execute_callback=lambda handle: self.execute_callback(handle, avoid_collisions=False),
            goal_callback=self.goal_callback, cancel_callback=self.cancel_callback, callback_group=callback_group,
        )
        self.get_logger().info(
            "Cartesian path action server ready "
            f"(use_moveit={self.get_parameter('use_moveit').value}, "
            f"execute_motion={self.get_parameter('execute_motion').value})"
        )

    def _robot_description(self):
        """URDF of the running robot_state_publisher, cached once read."""
        urdf = self.__dict__.get("_robot_description_xml")
        if not urdf:
            urdf = fetch_robot_description(self, callback_group=ReentrantCallbackGroup())
            self.__dict__["_robot_description_xml"] = urdf
        return urdf

    def _arm_chain(self, planning_group):
        """Cached KDL chain from the active robot_state_publisher URDF."""
        chains = self.__dict__.setdefault("_arm_chains", {})
        if planning_group in chains:
            return chains[planning_group]
        try:
            from construct_robot.core.keyboard_jog_kinematics import ArmChain
            urdf = CartesianPathActionServer._robot_description(self)
            arm = planning_group.split("_")[0]
            chain = ArmChain(urdf, f"{arm}_manipulator_base_link", tip_link_for_group(planning_group))
        except Exception as error:
            raise RuntimeError(f"Cannot verify constant TCP speed: {error}") from error
        chains[planning_group] = chain
        return chain

    def _world_chain(self, planning_group):
        """Cached chain planning frame -> TCP for checking plans in the request frame."""
        chains = self.__dict__.setdefault("_world_chains", {})
        if planning_group not in chains:
            try:
                chains[planning_group] = planning_frame_chain(
                    CartesianPathActionServer._robot_description(self),
                    self.get_parameter("planning_frame").value,
                    planning_group,
                )
            except Exception as error:
                raise RuntimeError(f"Cannot verify the planned TCP path: {error}") from error
        return chains[planning_group]

    def _verify_path_fidelity(self, planning_group, waypoints, solution):
        """Commanded TCP vs requested path; refuses IK branch changes."""
        if not self.get_parameter("path_fidelity_check").value:
            return None
        return verify_path_fidelity(
            self._world_chain(planning_group),
            waypoints,
            solution,
            self.get_parameter("path_deviation_limit_mm").value,
            self.get_parameter("path_orientation_limit_deg").value,
        )

    def _joint_motion_limits(self, planning_group):
        """Read enabled v/a/jerk limits from the active MoveIt configuration."""
        cached = self.__dict__.setdefault("_joint_motion_limits_cache", {})
        if planning_group in cached:
            return cached[planning_group]
        chain = self._arm_chain(planning_group)
        fields = (("velocity", "max_velocity"), ("acceleration", "max_acceleration"),
                  ("jerk", "max_jerk"))
        parameter_names = [
            f"robot_description_planning.joint_limits.{name}.{field}"
            for name in chain.joint_names
            for derivative, maximum in fields
            for field in (f"has_{derivative}_limits", maximum)
        ]
        client = self.create_client(GetParameters, "/move_group/get_parameters",
                                    callback_group=ReentrantCallbackGroup())
        try:
            if not client.wait_for_service(timeout_sec=2.0):
                raise RuntimeError("move_group joint limit parameters unavailable")
            reply = self._wait_for_future(
                client.call_async(GetParameters.Request(names=parameter_names)),
                5.0, "joint derivative limits",
            )
        finally:
            self.destroy_client(client)
        if reply is None or len(reply.values) != len(parameter_names):
            raise RuntimeError("Incomplete MoveIt joint derivative limits")
        limits = {}
        values = iter(reply.values)
        for name, urdf_speed in zip(chain.joint_names, chain.velocity_limits):
            limits[name] = {}
            for derivative, _maximum in fields:
                enabled, value = next(values), next(values)
                maximum = value.double_value if value.type == 3 else value.integer_value
                if (enabled.type != 1 or not enabled.bool_value or value.type not in (2, 3)
                        or not math.isfinite(maximum) or maximum <= 0.0):
                    raise RuntimeError(f"Constant-speed planning needs an enabled, positive {name} {derivative} limit")
                limits[name][derivative] = float(maximum)
            if not math.isfinite(urdf_speed) or urdf_speed <= 0.0:
                raise RuntimeError(f"Invalid URDF velocity limit for {name}")
            limits[name]["velocity"] = min(limits[name]["velocity"], float(urdf_speed))
        cached[planning_group] = limits
        return limits

    def _retime_constant_tcp_speed(self, planning_group, trajectory, ramp, target_speed, spacing=0.005):
        """Return the retimed copy, uniform slowdown and actual ramp duration."""
        chain = self._arm_chain(planning_group)
        try:
            candidate = copy.deepcopy(trajectory)
            fk_position = lambda q: tuple(chain.fk(q)[0])
            progress = tcp_progress(candidate, fk_position, chain.joint_names)
            resample_uniform_progress(candidate, progress, spacing)
            progress = tcp_progress(candidate, fk_position, chain.joint_names)
            retime_trajectory_constant_velocity(
                candidate, ramp_duration_s=ramp, progress=progress, target_speed=target_speed,
                smooth_ramp=True,
            )
            stretch = limit_trajectory_derivatives(candidate, self._joint_motion_limits(planning_group))
        except (ValueError, IndexError) as error:
            raise RuntimeError(f"Constant TCP speed retiming rejected: {error}") from error
        effective_ramp = min(ramp, progress[-1] / target_speed) * stretch
        return candidate, stretch, effective_ramp

    def publish_weld_markers(self, waypoints, visible=True):
        frame = self.get_parameter("planning_frame").value
        stamp = self.get_clock().now().to_msg()
        if not visible:
            waypoints = []
        markers, pose_array = make_weld_visualization(
            waypoints, frame, stamp
        )
        self._pose_publisher.publish(pose_array)
        self._marker_publisher.publish(markers)
        self.get_logger().info(
            f"Published {len(waypoints)} weld 6D frames on "
            "/weld_path_markers and /weld_6d_poses"
        )

    @staticmethod
    def _wait_for_future(future, timeout, operation):
        return wait_for_future(future, timeout, operation)

    def plan_with_moveit(
        self,
        request,
        waypoints=None,
        start_state=None,
        publish=True,
        *,
        avoid_collisions=True,
    ):
        if request.waypoint_hold_s:
            return self.plan_with_holds(request, start_state, publish)
        if not self._cartesian_client.wait_for_service(timeout_sec=5.0):
            raise RuntimeError("/compute_cartesian_path service unavailable")
        cartesian = GetCartesianPath.Request()
        cartesian.header.frame_id = self.get_parameter("planning_frame").value
        if start_state is None:
            cartesian.start_state.is_diff = True
        else:
            cartesian.start_state = copy.deepcopy(start_state)
        cartesian.group_name = request.planning_group
        cartesian.link_name = tip_link_for_group(request.planning_group)
        effective_waypoints = (
            request.waypoints if waypoints is None else waypoints
        )
        cartesian.waypoints = effective_waypoints
        cartesian.max_step = request.interpolation_step
        cartesian.jump_threshold = 0.0
        cartesian.avoid_collisions = avoid_collisions
        response = self._wait_for_future(
            self._cartesian_client.call_async(cartesian),
            PLANNING_TIMEOUT,
            "MoveIt Cartesian planning",
        )
        if response is None:
            raise RuntimeError("MoveIt Cartesian service returned no response")
        if (response.fraction >= 0.999 and len(response.solution.joint_trajectory.points) < 2
                and 1e-5 < cartesian_path_length(effective_waypoints) <= SHORT_PATH_MAX_LENGTH_M):
            self._rebuild_short_path(request, effective_waypoints, response, avoid_collisions=avoid_collisions)
        if request.tcp_speed_m_s > 0.0:
            applied_scale, achieved_speed = scale_trajectory_to_tcp_speed(
                response.solution,
                effective_waypoints,
                request.tcp_speed_m_s,
            )
        else:
            scale_trajectory_speed(response.solution, request.velocity_scale)

        if request.linear_motion_profile:
            ramp = LINEAR_TCP_RAMP_DURATION_S if request.tcp_speed_m_s > 0.0 else None
            if request.tcp_speed_m_s > 0.0:
                response.solution, stretch, ramp = self._retime_constant_tcp_speed(
                    request.planning_group, response.solution, ramp, achieved_speed,
                    request.interpolation_step,
                )
                achieved_speed /= stretch
                applied_scale /= stretch
            else:
                retime_trajectory_constant_velocity(response.solution)
                stretch = limit_trajectory_derivatives(
                    response.solution, self._joint_motion_limits(request.planning_group),
                )
            if stretch > 1.0:
                self.get_logger().warning(
                    f"Joint velocity/acceleration/jerk limits require uniform time stretch {stretch:.6f}; "
                    "the path speed profile is preserved at a reduced speed"
                )

        if request.tcp_speed_m_s > 0.0:
            final_duration = trajectory_duration_seconds(response.solution)
            path_length = cartesian_path_length(effective_waypoints)
            final_average = (
                path_length / final_duration if final_duration > 1e-9 else 0.0
            )
            if request.linear_motion_profile:
                speed_description = (
                    f"TCP cruise target={request.tcp_speed_m_s * 1000.0:.2f}mm/s, "
                    f"planned cruise={achieved_speed * 1000.0:.2f}mm/s, "
                    f"planned average={final_average * 1000.0:.2f}mm/s, "
                    f"ramp={ramp:.2f}s each, "
                    f"timing_scale={applied_scale:.3f}, profile=linear"
                )
            else:
                speed_description = (
                    f"TCP average target={request.tcp_speed_m_s * 1000.0:.2f}mm/s, "
                    f"planned average={final_average * 1000.0:.2f}mm/s, "
                    f"timing_scale={applied_scale:.3f}, profile=s_curve"
                )
        else:
            speed_description = (
                f"velocity_scale={request.velocity_scale:.2f}, "
                f"profile={'linear' if request.linear_motion_profile else 's_curve'}"
            )

        # A complete plan can still hide an IK branch change: MoveIt Humble
        # ignores absolute jump thresholds and returns fraction 1.0 for it.
        # (Incomplete plans are refused by the callers.)
        fidelity = None
        if response.fraction >= 0.999 and len(response.solution.joint_trajectory.points) > 1:
            fidelity = self._verify_path_fidelity(
                request.planning_group, effective_waypoints, response.solution,
            )

        if publish:
            self.publish_trajectories(
                response.start_state,
                [response.solution],
            )
        self.get_logger().info(
            f"MoveIt path fraction={response.fraction:.3f}, "
            f"points={len(response.solution.joint_trajectory.points)}, "
            f"{speed_description}"
            + ("" if fidelity is None else f", {describe_fidelity(fidelity)}")
        )
        return response

    def plan_with_holds(self, request, start_state=None, publish=True):
        """Plan stop-to-stop legs, concatenate into one cancelable trajectory."""
        holds = list(request.waypoint_hold_s)
        if len(holds) != len(request.waypoints) or not all(
                math.isfinite(v) and 0 <= v <= 10 for v in holds):
            raise ValueError("Waypoint holds must match poses and be 0..10 s")
        if len(holds) < 2 or holds[0] != 0:
            raise ValueError("Hold paths require two poses and no initial hold")
        factor = weave_acceleration_factor(request)
        speedups, slow_legs = [], 0
        combined = None
        offset = 0.0
        state = start_state
        segment_start = 0
        started, legs = time.monotonic(), 0
        for index in range(1, len(request.waypoints)):
            # A zero-hold center/lead waypoint is a pass-through, not a stop.
            # Splitting a 1 mm lead into its own TOTG path can produce zero
            # duration. Retain that geometry inside the next dwell-to-dwell leg.
            if holds[index] == 0 and index < len(request.waypoints) - 1:
                continue
            # Shallow copy + only this leg's poses: deep-copying the whole request per leg cost ~25 ms each
            # (a 600-pose weave: ~100 legs, seconds parked at the weld start before ARC ON; 2026-10-15).
            leg = copy.copy(request)
            leg.waypoint_hold_s = []
            leg.linear_motion_profile = False
            leg.waypoints = copy.deepcopy(request.waypoints[segment_start:index+1])
            try:
                response = self.plan_with_moveit(leg, start_state=state, publish=False)
            except (RuntimeError, ValueError) as error:
                length_mm = cartesian_path_length(leg.waypoints) * 1000.0
                raise RuntimeError(
                    f"Capping leg {segment_start}->{index} ({length_mm:.3f} mm): {error}"
                ) from error
            if response.fraction < 0.999 or not response.solution.joint_trajectory.points:
                raise RuntimeError(f"Capping leg {index} is incomplete; execution inhibited")
            desired = (cartesian_path_length(leg.waypoints) / request.tcp_speed_m_s
                       if request.tcp_speed_m_s > 0.0 else 0.0)
            if desired > 1e-9:      # a zero-length leg (repeated pose) has no speed target
                if factor > 1.0:
                    try:
                        speedup = speed_up_to_duration(response.solution, desired,
                                                       self._joint_motion_limits(request.planning_group), factor)
                    except (RuntimeError, ValueError) as error:
                        speedup = 1.0       # keep the planner's slower, in-limit timing
                        self.get_logger().warning(f"Weave leg {segment_start}->{index} speed-up skipped: {error}")
                    if speedup > 1.0:
                        speedups.append(speedup)
                if trajectory_duration_seconds(response.solution) > desired * 1.01:
                    slow_legs += 1
            first_leg = combined is None
            if first_leg:
                combined = copy.deepcopy(response)
                combined.solution.joint_trajectory.points = []
            points = copy.deepcopy(response.solution.joint_trajectory.points)
            if len(points) < 2:
                raise RuntimeError(f"Capping leg {index} has no travel trajectory")
            points[0].velocities = [0.0]*len(points[0].positions)
            points[0].accelerations = [0.0]*len(points[0].positions)
            names = response.solution.joint_trajectory.joint_names
            if names != combined.solution.joint_trajectory.joint_names:
                raise RuntimeError("Capping joint order changed")
            for point in points:
                seconds = point.time_from_start.sec + point.time_from_start.nanosec*1e-9 + offset
                ns = round(seconds*1e9)
                point.time_from_start.sec, point.time_from_start.nanosec = divmod(ns, 1000000000)
            endpoint = points[-1]
            endpoint.velocities = [0.0]*len(endpoint.positions)
            endpoint.accelerations = [0.0]*len(endpoint.positions)
            combined.solution.joint_trajectory.points.extend(points if first_leg else points[1:])
            offset = endpoint.time_from_start.sec + endpoint.time_from_start.nanosec*1e-9
            if holds[index] > 0:
                held = copy.deepcopy(endpoint)
                offset += holds[index]
                held.time_from_start.sec, held.time_from_start.nanosec = divmod(round(offset*1e9), 1000000000)
                combined.solution.joint_trajectory.points.append(held)
            state = copy.deepcopy(response.start_state)
            positions = dict(zip(names, endpoint.positions))
            state.joint_state.position = [positions.get(n, p) for n, p in
                                         zip(state.joint_state.name, state.joint_state.position)]
            state.joint_state.velocity = []
            state.joint_state.effort = []
            state.is_diff = False
            segment_start = index
            legs += 1
        legs_finished = time.monotonic()
        self.get_logger().info(
            f"Planned {legs} dwell-to-dwell legs ({len(request.waypoints)} waypoints) in "
            f"{legs_finished - started:.2f} s"
        )
        if speedups or slow_legs:
            self.get_logger().warning(
                f"Weave legs vs requested TCP speed: acceleration factor {factor:g} · "
                + (f"{len(speedups)} legs shortened x{min(speedups):.3f}..x{max(speedups):.3f} · "
                   if speedups else "")
                + f"{slow_legs}/{legs} legs still >1% slower than requested (joint limits)")
        self._lead_servo_lag(combined, request.planning_group)
        self.get_logger().info(
            f"Dwell path preparation: legs={legs_finished - started:.3f} s, "
            f"servo lead/check={time.monotonic() - legs_finished:.3f} s, "
            f"total={time.monotonic() - started:.3f} s (planning only; no robot motion)"
        )
        if publish:
            self.publish_trajectories(combined.start_state, [combined.solution])
        return combined

    def _rebuild_short_path(self, request, waypoints, response, *, avoid_collisions=True):
        """A short complete path MoveIt returned as one point at t = 0 (its time parameterization drops joint motion
        below ~1 mrad; 2026-11-08 14:13 a 1.4 mm weave leg): solve IK at every waypoint with the requested
        collision policy and the previous knot as the seed. Fit a smoothstep at the requested TCP speed (or 10 mm/s),
        stretched only as the joint velocity / acceleration limits need (as MoveIt's own time-optimal legs; 14:28:
        the jerk limit stretched a 1.4 mm leg 39x - a 2.3 s stop at the weld start). The caller's path-fidelity check
        verifies the TCP path as for any plan."""
        trajectory = response.solution.joint_trajectory
        names = list(trajectory.joint_names)
        state = response.start_state.joint_state
        by_name = dict(zip(state.name, state.position))
        if not names or any(n not in by_name for n in names):
            raise RuntimeError("short path: the start state lacks the planning joints")
        if not self._ik_client.wait_for_service(timeout_sec=2.0):
            raise RuntimeError("short path: /compute_ik unavailable")
        knots = [[float(by_name[n]) for n in names]]
        lengths = [0.0]
        for index, pose in enumerate(waypoints):
            ik = GetPositionIK.Request()
            ik.ik_request.group_name = request.planning_group
            ik.ik_request.robot_state = copy.deepcopy(response.start_state)
            ik.ik_request.robot_state.joint_state.name = list(names)
            ik.ik_request.robot_state.joint_state.position = list(knots[-1])
            ik.ik_request.robot_state.is_diff = True
            ik.ik_request.ik_link_name = tip_link_for_group(request.planning_group)
            ik.ik_request.pose_stamped.header.frame_id = self.get_parameter("planning_frame").value
            ik.ik_request.pose_stamped.pose = copy.deepcopy(pose)
            ik.ik_request.avoid_collisions = avoid_collisions
            ik.ik_request.timeout.nanosec = 500_000_000
            result = self._wait_for_future(self._ik_client.call_async(ik), PLANNING_TIMEOUT, "short path IK")
            if result is None or result.error_code.val != 1:
                raise RuntimeError(f"short path: IK failed at waypoint {index} "
                                   f"({None if result is None else result.error_code.val})")
            solved = dict(zip(result.solution.joint_state.name, result.solution.joint_state.position))
            q = [float(solved[n]) + 2 * math.pi * round((knots[-1][j] - float(solved[n])) / (2 * math.pi))
                 for j, n in enumerate(names)]
            if max(abs(a - b) for a, b in zip(q, knots[-1])) > 0.05:
                raise RuntimeError(f"short path: IK jumps {max(abs(a - b) for a, b in zip(q, knots[-1])):.3f} rad "
                                   f"at waypoint {index}")
            step = cartesian_path_length([waypoints[index - 1], pose]) if index else 0.0
            if index == 0:
                # a leg's first waypoint is normally the start state itself; after the start-touch smooth stop the
                # robot can sit a fraction of a mm off it (19:33: 0.2 mm, the wrist > 1 mrad) - then, as MoveIt
                # plans start -> every waypoint, that offset is the leg's first step
                if max(abs(a - b) for a, b in zip(q, knots[0])) <= 1e-3:
                    continue
                step = self._start_offset_m(request, response.start_state, pose)
                if step > SHORT_PATH_START_OFFSET_MAX_M:
                    raise RuntimeError(f"short path: the start state is {step * 1e3:.2f} mm off the first waypoint "
                                       f"(limit {SHORT_PATH_START_OFFSET_MAX_M * 1e3:.1f} mm)")
            if step > 1e-9:
                knots.append(q)
                lengths.append(lengths[-1] + step)
        if len(knots) < 2:
            raise RuntimeError("short path: no motion after the start")
        speed = request.tcp_speed_m_s if request.tcp_speed_m_s > 0.0 else 0.010
        limits = self._joint_motion_limits(request.planning_group)
        nominal = lengths[-1] / speed
        times, positions, velocities, accelerations = smoothstep_knot_path(
            knots, lengths, nominal, limits=[limits[n] for n in names])
        template = trajectory.points[0] if trajectory.points else JointTrajectoryPoint()
        points = []
        for t, p, v, a in zip(times, positions, velocities, accelerations):
            point = copy.deepcopy(template)
            point.positions, point.velocities = [float(x) for x in p], [float(x) for x in v]
            point.accelerations, point.effort = [float(x) for x in a], []
            point.time_from_start.sec, point.time_from_start.nanosec = divmod(int(round(t * 1e9)), 1_000_000_000)
            points.append(point)
        trajectory.points = points
        stretch = float(times[-1]) / nominal
        self.get_logger().warning(
            f"Short path ({lengths[-1] * 1e3:.3f} mm, {len(waypoints)} waypoints) came back as one point from MoveIt; "
            f"rebuilt from IK knots (smooth spline) over {trajectory_duration_seconds(response.solution):.3f} s "
            f"(velocity / acceleration limit stretch {stretch:.3f})")

    def _start_offset_m(self, request, start_state, pose):
        """TCP distance [m] between a start state (FK on move_group) and a waypoint pose."""
        if not self._fk_client.wait_for_service(timeout_sec=2.0):
            raise RuntimeError("short path: /compute_fk unavailable")
        fk = GetPositionFK.Request()
        fk.header.frame_id = self.get_parameter("planning_frame").value
        fk.fk_link_names = [tip_link_for_group(request.planning_group)]
        fk.robot_state = copy.deepcopy(start_state)
        result = self._wait_for_future(self._fk_client.call_async(fk), PLANNING_TIMEOUT, "short path FK")
        if result is None or result.error_code.val != 1 or not result.pose_stamped:
            raise RuntimeError("short path: FK of the start state failed")
        return cartesian_path_length([result.pose_stamped[0].pose, pose])

    def _lead_servo_lag(self, plan, planning_group):
        """Lead a dwell path's command by the RB Servo-J lag (preview and execution use this same trajectory).

        The planned trajectory is time-optimal (its accelerations sit on the limits), so the leading command itself
        always shows larger accelerations than the planned one - that is the point: the Servo-J lag filters them
        back. The gate is therefore on the motion the robot makes of the command (first-order lag tau at 125 Hz):
        its velocity / acceleration within the joint limits or the planned trajectory's own peaks, whichever is
        higher (SERVO_LAG_REALIZED_TOLERANCE for the discretization; 13:30: the planned weave itself showed ~0.7
        rad/s^2 on joint 1 against the 0.5 limit at 8 ms),
        the command's velocity within the limits, and the tracking error smaller than without the lead; otherwise
        the uncompensated plan is kept (2026-11-08 12:53: the old command-side jerk gate skipped every weave)."""
        tau = [float(v) for v in self.get_parameter("hold_path_servo_lag_s").value]
        if not tau or max(tau) <= 0.0:
            return
        label = (f"{tau[0] * 1e3:.0f} ms" if len(set(tau)) == 1
                 else "(" + "/".join(f"{v * 1e3:.0f}" for v in tau) + ") ms")
        candidate = copy.deepcopy(plan.solution)
        try:
            change = servo_lag_lead(candidate, tau)
            limits = self._joint_motion_limits(planning_group)
            command = joint_spline_peaks(candidate)
            check = servo_lag_check(plan.solution, candidate, tau)
        except (RuntimeError, ValueError) as error:
            self.get_logger().warning(f"Servo-lag lead {label} skipped: {error}")
            return
        over = [f"command {name} velocity" for name, values in command.items()
                if values["velocity"] > limits.get(name, {}).get("velocity", float("inf")) * (1.0 + 1e-6)]
        for name, values in check["realized"].items():
            for d in ("velocity", "acceleration"):
                # the bound: the joint limit, or the planned trajectory's own peak (same 8 ms evaluation) when that
                # is higher - the robot may follow the plan, not move harder than it
                bound = max(limits.get(name, {}).get(d, float("inf")), check["planned"][name][d])
                if values[d] > bound * (1.0 + SERVO_LAG_REALIZED_TOLERANCE):
                    over.append(f"robot {name} {d} {values[d]:.3f} > {bound:.3f} (limit "
                                f"{limits.get(name, {}).get(d, float('inf')):.3f}, planned {check['planned'][name][d]:.3f})")
        if check["error_lead_rad"] >= check["error_raw_rad"]:
            over.append(f"no tracking gain ({check['error_lead_rad'] * 1e3:.2f} >= {check['error_raw_rad'] * 1e3:.2f} mrad)")
        if over:
            self.get_logger().warning(f"Servo-lag lead {label} skipped: {', '.join(over)}")
            return
        plan.solution = candidate
        self.get_logger().info(
            f"Servo-lag lead {label} applied to the dwell path (max joint lead {change * 1e3:.2f} mrad; "
            f"modelled tracking error {check['error_raw_rad'] * 1e3:.2f} -> {check['error_lead_rad'] * 1e3:.2f} mrad)")

    def publish_trajectories(self, start_state, trajectories):
        display = DisplayTrajectory()
        display.model_id = "construct_robot_0528"
        display.trajectory_start = copy.deepcopy(start_state)
        display.trajectory.extend(copy.deepcopy(trajectories))
        self._display_publisher.publish(display)

    @staticmethod
    def plan_signature(request):
        """Return the path/planning values which define an approved plan."""
        pose_values = []
        for pose in request.waypoints:
            pose_values.extend(
                (
                    pose.position.x,
                    pose.position.y,
                    pose.position.z,
                    pose.orientation.x,
                    pose.orientation.y,
                    pose.orientation.z,
                    pose.orientation.w,
                )
            )
        return (
            request.planning_group,
            request.interpolation_step,
            request.velocity_scale,
            request.tcp_speed_m_s,
            request.linear_motion_profile,
            tuple(request.waypoint_hold_s),
            tuple(pose_values),
            tuple(request.start_joint_positions),
            weave_acceleration_factor(request),
        )

    def _requested_start_state(self, request):
        """RobotState from request.start_joint_positions, or None for the current state."""
        positions = list(request.start_joint_positions)
        if not positions:
            return None
        names = list(self._arm_chain(request.planning_group).joint_names)
        if len(positions) != len(names) or not all(math.isfinite(v) for v in positions):
            raise ValueError(f"start_joint_positions needs {len(names)} finite values")
        state = RobotState()
        state.is_diff = True
        state.joint_state.name = names
        state.joint_state.position = positions
        return state

    def approve_plan(self, request, response, *, avoid_collisions=True):
        with self._approved_plan_lock:
            self._approved_plans[avoid_collisions] = self.plan_signature(request), copy.deepcopy(response)

    def approved_plan(self, request, *, avoid_collisions=True):
        signature = self.plan_signature(request)
        with self._approved_plan_lock:
            planned_signature, response = self._approved_plans.get(avoid_collisions, (None, None))
            if signature != planned_signature:
                raise RuntimeError(
                    "No matching approved plan. Press Plan Preview again "
                    "after every path or speed change."
                )
            return copy.deepcopy(response)

    def consume_approved_plan(self, *, avoid_collisions=True):
        with self._approved_plan_lock:
            self._approved_plans.pop(avoid_collisions, None)

    def execute_moveit_trajectory(self, trajectory, goal_handle=None):
        key = None if goal_handle is None else bytes(goal_handle.goal_id.uuid)
        call = ActionCall("MoveIt trajectory execution")
        with self._execute_handle_lock:
            self._execute_calls[key] = call
            canceled = key in self._canceled_execute_goals
        if canceled or (goal_handle is not None and goal_handle.is_cancel_requested):
            call.cancel()
        try:
            if not self._execute_client.wait_for_server(timeout_sec=5.0):
                raise RuntimeError("/execute_trajectory action unavailable")
            goal = ExecuteTrajectory.Goal()
            goal.trajectory = trajectory
            call.send(self._execute_client, goal)
            return call.wait(
                PLANNING_TIMEOUT,
                max(EXECUTION_TIMEOUT, trajectory_duration_seconds(trajectory) + 30.0),
            )
        except TimeoutError as error:
            raise RuntimeError(str(error)) from error
        finally:
            with self._execute_handle_lock:
                if self._execute_calls.get(key) is call:
                    self._execute_calls.pop(key)

    def goal_callback(self, goal_request):
        if goal_request.planning_group not in PLANNING_GROUP_TIPS:
            self.get_logger().warning(
                f"Rejected unsupported planning group: "
                f"{goal_request.planning_group}"
            )
            return GoalResponse.REJECT
        if (
            not goal_request.waypoints
            or not math.isfinite(goal_request.interpolation_step)
            or goal_request.interpolation_step <= 0.0
            or not math.isfinite(goal_request.velocity_scale)
            or goal_request.velocity_scale <= 0.0
            or goal_request.velocity_scale > 1.0
            or not math.isfinite(goal_request.tcp_speed_m_s)
            or goal_request.tcp_speed_m_s < 0.0
        ):
            self.get_logger().warning(
                "Rejected path, interpolation, velocity scale, or TCP speed"
            )
            return GoalResponse.REJECT
        if not all(pose_is_valid(pose) for pose in goal_request.waypoints):
            self.get_logger().warning("Rejected non-finite pose or zero quaternion")
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def cancel_callback(self, goal_handle):
        key = None if goal_handle is None else bytes(goal_handle.goal_id.uuid)
        with self._execute_handle_lock:
            self._canceled_execute_goals.add(key)
            call = self._execute_calls.get(key)
        if call is not None:
            call.cancel()
            if call.cancel_error:
                self.get_logger().error(f"Failed to cancel /execute_trajectory: {call.cancel_error}")
            else:
                self.get_logger().warning(
                    "Forwarded Cartesian cancel to /execute_trajectory"
                )
        return CancelResponse.ACCEPT

    def execute_callback(self, goal_handle, *, plate_joint_path=False, avoid_collisions=True):
        key = bytes(goal_handle.goal_id.uuid)
        try:
            return self._execute_callback(goal_handle, plate_joint_path=plate_joint_path, avoid_collisions=avoid_collisions)
        finally:
            with self._execute_handle_lock:
                self._canceled_execute_goals.discard(key)

    def _execute_callback(self, goal_handle, *, plate_joint_path=False, avoid_collisions=True):
        request = goal_handle.request
        result = CartesianPath.Result()
        received = time.monotonic()
        approved_execute = bool(request.execute_requested and request.reuse_approved_plan)
        use_moveit = self.get_parameter("use_moveit").value
        if not avoid_collisions and (
            not use_moveit or request.planning_group != "right_manipulator" or not request.start_joint_positions
            or request.waypoint_hold_s or (request.execute_requested and not approved_execute)
        ):
            goal_handle.abort()
            result.message = "H형강 끝점 접근에는 오른팔의 시작 관절값과 사전 계획이 필요합니다."
            return result
        if not approved_execute:
            self.publish_weld_markers(
                request.waypoints,
                request.visualize_path,
            )

        moveit_plan = None
        if plate_joint_path and not use_moveit:
            goal_handle.abort()
            result.success = False
            result.message = "평판 관절 연속성 검사는 MoveIt 계획이 필요합니다."
            return result
        if use_moveit:
            try:
                if request.reuse_approved_plan:
                    moveit_plan = self.approved_plan(request, avoid_collisions=avoid_collisions)
                    self.get_logger().info(
                        "Using the exact matching GUI-approved trajectory"
                    )
                else:
                    moveit_plan = self.plan_with_moveit(
                        request, start_state=self._requested_start_state(request),
                        avoid_collisions=avoid_collisions,
                        **({"publish": False} if plate_joint_path else {}))
                if moveit_plan.fraction < 0.999:
                    goal_handle.abort()
                    result.success = False
                    result.message = (
                        f"MoveIt planned only {moveit_plan.fraction:.1%} "
                        "of the Cartesian path"
                    )
                    result.final_pose = request.waypoints[-1]
                    return result
                if plate_joint_path:
                    from construct_robot.core.plate_motion import check_plate_joint_path

                    trajectory = moveit_plan.solution.joint_trajectory
                    check_plate_joint_path(trajectory.joint_names, [p.positions for p in trajectory.points])
                    if not approved_execute:
                        self.publish_trajectories(moveit_plan.start_state, [moveit_plan.solution])
                if not request.execute_requested:
                    self.approve_plan(request, moveit_plan, avoid_collisions=avoid_collisions)
            except (RuntimeError, ValueError) as error:
                goal_handle.abort()
                result.success = False
                result.message = str(error)
                result.final_pose = request.waypoints[-1]
                return result
        start = request.waypoints[0]
        sampled_path = []
        segment_count = len(request.waypoints)

        for waypoint_index, target in enumerate(request.waypoints):
            distance = math.sqrt(
                (target.position.x - start.position.x) ** 2
                + (target.position.y - start.position.y) ** 2
                + (target.position.z - start.position.z) ** 2
            )
            samples = max(1, math.ceil(distance / request.interpolation_step))
            for sample_index in range(1, samples + 1):
                if goal_handle.is_cancel_requested:
                    goal_handle.canceled()
                    result.success = False
                    result.message = "Cartesian path canceled"
                    result.sampled_path = sampled_path
                    result.final_pose = sampled_path[-1] if sampled_path else start
                    return result

                current = interpolate_pose(start, target, sample_index / samples)
                sampled_path.append(current)
                if approved_execute:
                    continue
                feedback = CartesianPath.Feedback()
                feedback.current_pose = current
                feedback.waypoint_index = waypoint_index
                feedback.progress = float(
                    (waypoint_index + sample_index / samples) / segment_count
                )
                feedback.phase = "PLAN PREVIEW"
                goal_handle.publish_feedback(feedback)
            start = target

        executed = False
        if moveit_plan is not None and request.execute_requested:
            if not self.get_parameter("execute_motion").value:
                goal_handle.abort()
                result.success = False
                result.message = (
                    "Execution requested but the server was launched with "
                    "execute_motion:=false"
                )
                result.final_pose = request.waypoints[-1]
                result.sampled_path = sampled_path
                return result
            if request.reuse_approved_plan:
                self.consume_approved_plan(avoid_collisions=avoid_collisions)
            self.get_logger().info(
                f"Cartesian goal -> trajectory sent in {time.monotonic() - received:.3f} s "
                f"({len(request.waypoints)} waypoints, {'approved plan' if approved_execute else 'planned now'})"
            )
            try:
                execute_result = self.execute_moveit_trajectory(
                    moveit_plan.solution, goal_handle=goal_handle,
                )
                if goal_handle.is_cancel_requested:
                    goal_handle.canceled()
                    result.success = False
                    result.message = "Cartesian execution canceled"
                    result.final_pose = request.waypoints[-1]
                    result.sampled_path = sampled_path
                    return result
                if execute_result.error_code.val != 1:
                    goal_handle.abort()
                    result.success = False
                    result.message = (
                        "MoveIt execution failed with code "
                        f"{execute_result.error_code.val}"
                    )
                    result.final_pose = request.waypoints[-1]
                    result.sampled_path = sampled_path
                    return result
                executed = True
            except RuntimeError as error:
                if goal_handle.is_cancel_requested:
                    goal_handle.canceled()
                else:
                    goal_handle.abort()
                result.success = False
                result.message = str(error)
                result.final_pose = request.waypoints[-1]
                result.sampled_path = sampled_path
                return result

        goal_handle.succeed()
        result.success = True
        if executed:
            completion = "planned and executed on the active controller"
        elif moveit_plan is not None:
            completion = (
                "planned preview approved for matching path and speed"
            )
        else:
            completion = "sampled only; MoveIt is disabled"
        if request.tcp_speed_m_s > 0.0 and moveit_plan is not None:
            duration = trajectory_duration_seconds(moveit_plan.solution)
            length = cartesian_path_length(request.waypoints)
            achieved = length / duration if duration > 1e-9 else 0.0
            target_kind = (
                "cruise target" if request.linear_motion_profile else "average target"
            )
            speed_text = (
                f"TCP {target_kind} {request.tcp_speed_m_s * 1000.0:.2f} mm/s · "
                f"planned average {achieved * 1000.0:.2f} mm/s"
            )
        elif request.tcp_speed_m_s > 0.0:
            speed_text = (
                f"TCP target {request.tcp_speed_m_s * 1000.0:.2f} mm/s"
            )
        else:
            speed_text = f"{request.velocity_scale:.0%} velocity scale"
        profile_text = (
            "linear profile" if request.linear_motion_profile else "S-curve profile"
        )
        result.message = (
            f"Path for '{request.planning_group}' {completion} · "
            f"{len(sampled_path)} samples at "
            f"{speed_text} · {profile_text}"
        )
        result.final_pose = request.waypoints[-1]
        result.sampled_path = sampled_path
        return result


def main(args=None):
    rclpy.init(args=args)
    node = CartesianPathActionServer()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown(timeout_sec=2.0)
        executor.remove_node(node)
        try:
            node.destroy_node()
        except KeyboardInterrupt:
            pass
        rclpy.try_shutdown()
