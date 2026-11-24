"""Display checked Hongik scan paths and supervise whole-scan approval."""

from copy import deepcopy
import math
from time import monotonic, sleep
import xml.etree.ElementTree as ET

from moveit_msgs.msg import DisplayTrajectory, RobotState, RobotTrajectory


PREVIEW_TOPIC = "/display_planned_path"
PREVIEW_READY = "RVIZ PREVIEW READY"
SCAN_APPROVAL = "bf_scan"
NANOSECONDS = 1_000_000_000


def display_checked_scan(model_id, measured_state, segments):
    """Join checked approach/sweep trajectories in named joint order with their original timing."""
    if not segments:
        raise ValueError("no checked scan trajectory")
    first = segments[0]
    names = list(first.joint_names)
    if not names or len(set(names)) != len(names):
        raise ValueError("invalid scan joint names")
    combined = RobotTrajectory()
    combined.joint_trajectory.joint_names = names
    points = combined.joint_trajectory.points
    elapsed = 0
    for trajectory in segments:
        if set(trajectory.joint_names) != set(names) or len(trajectory.joint_names) != len(names) or not trajectory.points:
            raise ValueError("incomplete scan trajectory segment")
        order = [trajectory.joint_names.index(name) for name in names]
        previous_time = -1
        for i, source in enumerate(trajectory.points):
            time = source.time_from_start.sec * NANOSECONDS + source.time_from_start.nanosec
            if time <= previous_time or (i == 0 and time != 0):
                raise ValueError("invalid scan trajectory timestamps")
            previous_time = time
            point = deepcopy(source)
            point.positions = [source.positions[j] for j in order]
            if not all(math.isfinite(value) for value in point.positions):
                raise ValueError("non-finite scan joint position")
            for field in ("velocities", "accelerations", "effort"):
                values = getattr(source, field)
                if len(values):
                    setattr(point, field, [values[j] for j in order])
            if i == 0 and points:
                if any(abs(a - b) > 1e-6 for a, b in zip(points[-1].positions, point.positions)):
                    raise ValueError("scan trajectory changes joint branches between segments")
                continue
            point.time_from_start.sec, point.time_from_start.nanosec = divmod(elapsed + time, NANOSECONDS)
            points.append(point)
        elapsed += previous_time
    if len(points) < 2:
        raise ValueError("scan preview needs a moving trajectory")
    positions = dict(zip(measured_state.name, measured_state.position))
    positions.update(zip(names, points[0].positions))
    start = RobotState()
    start.joint_state.name = list(positions)
    start.joint_state.position = list(positions.values())
    return DisplayTrajectory(model_id=model_id, trajectory_start=start, trajectory=[combined])


def publish_checked_arrival(platform, joint_state, segments):
    """Send the already checked approach and descent to the GUI's RViz display."""
    from rclpy.duration import Duration
    from rclpy.qos import DurabilityPolicy, QoSProfile

    model = ET.fromstring(platform.robot_description).attrib["name"]
    message = display_checked_scan(model, joint_state, segments)
    node = platform.ctx.node
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    publisher = node.create_publisher(DisplayTrajectory, PREVIEW_TOPIC, qos)
    try:
        deadline = monotonic() + 2.0
        while not publisher.get_subscription_count() and monotonic() < deadline:
            sleep(0.05)
        publisher.publish(message)
        if not publisher.wait_for_all_acked(Duration(seconds=2)):
            raise RuntimeError("RViz did not acknowledge the approach preview")
    finally:
        node.destroy_publisher(publisher)


def scan_preview_class(*, publish_before_approval=None):
    """Check the complete path in the pinned scene before preview or sequence approval."""
    from scan_l0.scan_back_forth import STATUS_REFUSED, TURN_MOVE, ScanBackForth, _Stop, leg_name

    class PreviewScanBackForth(ScanBackForth):
        rviz_preview = None
        sequence_approved = False

        def _approach(self, plan, name="bf_approach"):
            approach = super()._approach(plan, name)
            self._check_stop("before building the RViz scan preview")
            try:
                self.rviz_preview = self._checked_preview(plan, approach)
            except Exception as error:
                if publish_before_approval is not None:
                    raise _Stop(STATUS_REFUSED, f"full scan preview failed: {error} (nothing sent)",
                                category="motion") from error
                self._p(f"RVIZ PREVIEW UNAVAILABLE: {error}")
            if publish_before_approval is not None:
                publish_before_approval(self.rviz_preview)
            return approach

        def _confirm(self, name, dist_m, rot_deg, kind, text, extra=""):
            if publish_before_approval is None:
                return super()._confirm(name, dist_m, rot_deg, kind, text, extra)
            self._check_stop(f"before executing '{name}'")
            if name == "bf_approach" and self.rviz_preview is not None and not self.sequence_approved:
                super()._confirm(SCAN_APPROVAL, dist_m, rot_deg, kind, text,
                                 "(approve the RViz path from approach through both scans and retreat)")
                self.sequence_approved = True
            elif not self.sequence_approved:
                raise _Stop(STATUS_REFUSED, "the complete scan has not been approved (nothing sent)", category="motion")

        def _checked_preview(self, plan, approach):
            backend = self.rs.backend
            approach_path = approach.check["_checked_plan"]["goal"].trajectory
            start_q = dict(zip(approach_path.joint_names, approach_path.points[-1].positions))
            measured = backend.p.pose.latest_joint_state()[1]
            moves = [(plan["T_from"], self.v_pos, self.accel, "bf_descend")]
            for leg in (1, 2):
                if leg == 2 and plan.get("leg2") is not None:
                    moves.append((plan["leg2"]["T_to"], self.v_pos, self.accel, TURN_MOVE))
                moves.append((self._leg_plan(plan, leg)["T_b"], self.v_scan, self.accel, leg_name(leg, plan["first_end"])))
            retreat = plan.get("leg2") or plan
            moves.append((retreat["T_pre"], self.v_pos, self.accel, "bf_retreat"))
            segments = [approach_path]
            checked = backend.check_linear_sequence_from(
                start_q, moves, timeout_s=self.motion_timeout_s, on_trajectory=segments.append,
            )
            if not checked["ok"] or len(segments) != len(moves) + 1:
                raise ValueError(f"{checked['move']} {checked['reason']}")
            model_id = ET.fromstring(backend.p.robot_description).attrib["name"]
            return display_checked_scan(model_id, measured, segments)

    return PreviewScanBackForth


# Keep dry-run previews available to a scan server that was launched before this update.
dry_run_preview_class = scan_preview_class
