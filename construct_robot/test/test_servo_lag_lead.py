"""servo_lag_lead: the lagged robot (first-order, tau) follows the planned joints of a dwell (weave) path."""
import math

import numpy as np
import pytest
from builtin_interfaces.msg import Duration
from moveit_msgs.msg import RobotTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint

from construct_robot.core.trajectory_limits import SERVO_LAG_TAU_S, servo_lag_lead


def _weave(dt=0.008, legs=6, leg_s=0.30, hold_s=0.25, amplitude=0.01):
    """One joint: smoothstep legs between +A and -A with holds (like a 3G weave's lateral joint)."""
    times, q, v, a = [], [], [], []
    t, x0 = 0.0, 0.0
    targets = [amplitude if k % 2 == 0 else -amplitude for k in range(legs)]
    for x1 in targets:
        for u in np.arange(0.0, 1.0, dt / leg_s):
            s = 10 * u**3 - 15 * u**4 + 6 * u**5
            ds = (30 * u**2 - 60 * u**3 + 30 * u**4) / leg_s
            dds = (60 * u - 180 * u**2 + 120 * u**3) / leg_s**2
            times.append(t + u * leg_s); q.append(x0 + (x1 - x0) * s); v.append((x1 - x0) * ds); a.append((x1 - x0) * dds)
        t += leg_s
        for h in np.arange(0.0, hold_s, dt):
            times.append(t + h); q.append(x1); v.append(0.0); a.append(0.0)
        t += hold_s
        x0 = x1
    times.append(t); q.append(x0); v.append(0.0); a.append(0.0)
    traj = RobotTrajectory()
    traj.joint_trajectory.joint_names = ["j"]
    for ti, qi, vi, ai in zip(times, q, v, a):
        point = JointTrajectoryPoint(positions=[qi], velocities=[vi], accelerations=[ai])
        point.time_from_start = Duration(sec=int(ti), nanosec=int(round((ti % 1) * 1e9)))
        traj.joint_trajectory.points.append(point)
    return traj, np.array(times), np.array(q)


def _lagged(times, command, tau, dt=0.0005):
    grid = np.arange(times[0], times[-1] + 0.5, dt)
    c = np.interp(grid, times, command)
    y = np.empty_like(grid)
    y[0] = c[0]
    for i in range(1, len(grid)):
        y[i] = y[i - 1] + (c[i - 1] - y[i - 1]) * dt / tau
    return grid, y


def _knots(traj):
    pts = traj.joint_trajectory.points
    return (np.array([p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in pts]),
            np.array([p.positions[0] for p in pts]))


def test_the_lead_makes_a_lagged_robot_reach_and_hold_the_weave_peaks():
    """A finer (0.5 ms) continuous lag than the 8 ms model: the robot still reaches and holds the planned peaks."""
    traj, times, planned = _weave()
    _g, raw = _lagged(times, planned, SERVO_LAG_TAU_S)
    raw_err = np.max(np.abs(np.interp(times, _g, raw) - planned))
    change = servo_lag_lead(traj, SERVO_LAG_TAU_S)
    t_cmd, command = _knots(traj)
    assert np.all(np.diff(t_cmd) > 0) and t_cmd[-1] == pytest.approx(times[-1] + 0.008)   # one period late
    # the robot holds each command sample for one 8 ms servo period (zero-order hold)
    grid = np.arange(t_cmd[0], t_cmd[-1] + 0.5, 0.0005)
    held = command[np.clip(np.searchsorted(t_cmd, grid, side="right") - 1, 0, len(command) - 1)]
    lead = np.empty_like(grid)
    lead[0] = held[0]
    for i in range(1, len(grid)):
        lead[i] = lead[i - 1] + (held[i - 1] - lead[i - 1]) * 0.0005 / SERVO_LAG_TAU_S
    err = np.max(np.abs(np.interp(times + 0.008, grid, lead) - planned))   # the plan, one servo period late
    assert change > 0.0 and err < 0.15 * raw_err                     # the lag nearly disappears
    for peak_time in np.flatnonzero(np.diff(planned) == 0.0)[::25]:   # at the end of every hold: on the peak
        assert abs(np.interp(times[peak_time] + 0.008, grid, lead) - planned[peak_time]) < 0.02 * 0.01


def test_points_at_rest_are_unchanged_and_tau_zero_is_identity():
    traj, _t, planned = _weave()
    servo_lag_lead(traj, 0.0)
    assert [p.positions[0] for p in traj.joint_trajectory.points] == list(planned)
    d = np.r_[np.diff(planned), 1.0]
    still = [k for k in range(4, len(d) - 4) if not np.any(d[k - 4:k + 4])]
    t_dwell = _t[still[len(still) // 2]]                               # inside a hold, 4 samples from its ends
    servo_lag_lead(traj, SERVO_LAG_TAU_S)
    first, last = traj.joint_trajectory.points[0], traj.joint_trajectory.points[-1]
    assert first.positions[0] == pytest.approx(planned[0]) and last.positions[0] == pytest.approx(planned[-1])
    t_cmd, command = _knots(traj)
    assert np.interp(t_dwell, t_cmd, command) == pytest.approx(np.interp(t_dwell, _t, planned), abs=1e-9)  # dwell
    with pytest.raises(ValueError):
        servo_lag_lead(traj, 0.5)


def _bang_bang_weave(accel=0.8, width=0.0015, hold=0.25, legs=6, dt=0.008):
    """A time-optimal weave like TOTG's stop-to-stop dwell legs: every leg at the acceleration limit."""
    times, q, v, a = [], [], [], []
    t, x0 = 0.0, 0.0
    for k in range(legs):
        x1 = width / 2 if k % 2 == 0 else -width / 2
        sign, leg = np.sign(x1 - x0), 2 * math.sqrt(abs(x1 - x0) / accel)
        for u in np.arange(0.0, leg, dt):
            r = leg - u
            first = u < leg / 2
            times.append(t + u)
            q.append(x0 + sign * accel * u * u / 2 if first else x1 - sign * accel * r * r / 2)
            v.append(sign * accel * (u if first else r))
            a.append(sign * accel if first else -sign * accel)
        t += leg
        for h in (0.0, hold):
            times.append(t + h); q.append(x1); v.append(0.0); a.append(0.0)
        t += hold + dt
        x0 = x1
    traj = RobotTrajectory()
    traj.joint_trajectory.joint_names = ["j"]
    for ti, qi, vi, ai in zip(times, q, v, a):
        point = JointTrajectoryPoint(positions=[qi], velocities=[vi], accelerations=[ai])
        point.time_from_start = Duration(sec=int(ti), nanosec=int(round((ti % 1) * 1e9)) % 1_000_000_000)
        traj.joint_trajectory.points.append(point)
    return traj


def test_a_time_optimal_weave_gets_the_lead_and_the_lagged_robot_stays_within_its_limits():
    """2026-11-08 12:53: the planner's weave legs sit on the acceleration limit, so the leading COMMAND always exceeds
    it (the old gate skipped every weave); the robot motion the lag makes of it stays at the planned peaks."""
    import copy
    from construct_robot.core.trajectory_limits import (SERVO_LAG_REALIZED_TOLERANCE, joint_spline_peaks,
                                                        servo_lag_check)
    planned = _bang_bang_weave()
    command = copy.deepcopy(planned)
    servo_lag_lead(command)
    assert joint_spline_peaks(command)["j"]["acceleration"] > 1.5 * 0.8           # the command alone looks "over"
    check = servo_lag_check(planned, command)
    assert check["error_lead_rad"] < 0.02 * check["error_raw_rad"]     # exact in the 8 ms lag model
    for d in ("velocity", "acceleration"):
        assert check["realized"]["j"][d] <= check["planned"]["j"][d] * (1 + SERVO_LAG_REALIZED_TOLERANCE)


def test_the_path_server_applies_the_lead_when_the_plan_itself_peaks_above_the_nominal_limit():
    """13:30: a planned weave already showed ~0.7 rad/s^2 (8 ms) against the 0.5 limit; the lagged robot following
    that plan is not harder than the plan, so the lead is applied (the bound is max(limit, planned peak))."""
    import copy
    from types import SimpleNamespace
    from construct_robot.nodes.cartesian_path_server import CartesianPathActionServer
    planned = _bang_bang_weave(accel=0.8)
    logs = []
    logger = SimpleNamespace(info=logs.append, warning=lambda m: logs.append("WARN " + m))
    host = SimpleNamespace(get_parameter=lambda name: SimpleNamespace(value=[SERVO_LAG_TAU_S]),
                           _joint_motion_limits=lambda group: {"j": {"velocity": 1.0, "acceleration": 0.5,
                                                                     "jerk": 5.0}},
                           get_logger=lambda: logger)
    plan = SimpleNamespace(solution=copy.deepcopy(planned))
    CartesianPathActionServer._lead_servo_lag(host, plan, "right_manipulator")
    assert logs and logs[-1].startswith("Servo-lag lead 77 ms applied"), logs
    assert plan.solution.joint_trajectory.points[5].positions != planned.joint_trajectory.points[5].positions
    slow = SimpleNamespace(solution=copy.deepcopy(planned))
    host._joint_motion_limits = lambda group: {"j": {"velocity": 0.01, "acceleration": 5.0, "jerk": 50.0}}
    CartesianPathActionServer._lead_servo_lag(host, slow, "right_manipulator")
    assert logs[-1].startswith("WARN Servo-lag lead 77 ms skipped: command j velocity")       # hard command limit


def test_per_joint_lags_are_inverted_exactly_in_the_model():
    """13:48 identification: the KIRO joints lag 0.115-0.165 s, not one 77 ms; each joint is led by its own tau."""
    import copy
    from construct_robot.core.trajectory_limits import SERVO_LAG_TAU_PER_JOINT_S, servo_lag_check
    one = _bang_bang_weave()
    planned = copy.deepcopy(one)
    planned.joint_trajectory.joint_names = [f"j{k}" for k in range(1, 7)]
    for k, point in enumerate(planned.joint_trajectory.points):
        point.positions = [point.positions[0] * (1 + 0.1 * j) for j in range(6)]
        point.velocities = [point.velocities[0] * (1 + 0.1 * j) for j in range(6)]
        point.accelerations = [point.accelerations[0] * (1 + 0.1 * j) for j in range(6)]
    command = copy.deepcopy(planned)
    servo_lag_lead(command, SERVO_LAG_TAU_PER_JOINT_S)
    check = servo_lag_check(planned, command, SERVO_LAG_TAU_PER_JOINT_S)
    assert check["error_lead_rad"] < 1e-9 < check["error_raw_rad"]
    single = copy.deepcopy(planned)
    servo_lag_lead(single, 0.077)                                    # one tau leaves the slower joints behind
    assert servo_lag_check(planned, single, SERVO_LAG_TAU_PER_JOINT_S)["error_lead_rad"] > 1e-5


def test_a_short_leg_moveit_collapsed_is_rebuilt_from_ik_knots():
    """2026-11-08 14:13: MoveIt returned a 1.4 mm weave leg as one point at t = 0 ("no usable timing"); the server
    rebuilds it from IK knots, starting and ending at rest, within the joint limits."""
    from types import SimpleNamespace
    from geometry_msgs.msg import Pose
    from moveit_msgs.msg import RobotState
    from construct_robot.nodes.cartesian_path_server import CartesianPathActionServer
    names = [f"j{k}" for k in range(1, 7)]
    start = RobotState()
    start.joint_state.name, start.joint_state.position = list(names), [0.1] * 6
    poses = []
    for k in range(4):
        pose = Pose()
        pose.position.x, pose.orientation.w = 0.0005 * k, 1.0
        poses.append(pose)
    response = SimpleNamespace(fraction=1.0, start_state=start, solution=RobotTrajectory())
    response.solution.joint_trajectory.joint_names = list(names)
    response.solution.joint_trajectory.points = [JointTrajectoryPoint(positions=[0.1] * 6)]

    class FakeFuture:
        def __init__(self, x):
            self.x = x

    def call_async(req):
        x = req.ik_request.pose_stamped.pose.position.x
        out = SimpleNamespace(error_code=SimpleNamespace(val=1),
                              solution=SimpleNamespace(joint_state=SimpleNamespace(
                                  name=list(names), position=[0.1 + x * 0.7] * 6)))
        return FakeFuture(out)
    logs = []
    host = SimpleNamespace(
        _ik_client=SimpleNamespace(wait_for_service=lambda timeout_sec: True, call_async=call_async),
        _wait_for_future=lambda future, timeout, op: future.x,
        get_parameter=lambda name: SimpleNamespace(value="World"),
        _joint_motion_limits=lambda group: {n: {"velocity": 1.0, "acceleration": 2.0, "jerk": 50.0} for n in names},
        get_logger=lambda: SimpleNamespace(warning=logs.append))
    request = SimpleNamespace(planning_group="right_manipulator", tcp_speed_m_s=0.004)
    CartesianPathActionServer._rebuild_short_path(host, request, poses, response)
    pts = response.solution.joint_trajectory.points
    assert len(pts) > 10 and logs and "rebuilt from IK knots" in logs[0]
    peaks_a = max(abs(a) for p in pts for a in p.accelerations)
    assert peaks_a <= 2.0 * 1.01                                                   # within the acceleration limit
    assert pts[0].positions == pytest.approx([0.1] * 6) and pts[-1].positions == pytest.approx([0.1 + 0.0015 * 0.7] * 6)
    assert list(pts[0].velocities) == [0.0] * 6 and list(pts[-1].velocities) == [0.0] * 6
    t_end = pts[-1].time_from_start.sec + pts[-1].time_from_start.nanosec * 1e-9
    assert t_end == pytest.approx(0.0015 / 0.004, rel=0.05)    # 1.5 mm at 4 mm/s: no jerk-limit stretch (14:28: 39x)


def _short_leg_case(first_x, gain=7.0):
    """A 4-waypoint 1.5 mm leg starting at x = first_x [m] while the robot (start state, FK x = 0) sits at x = 0; the
    fake IK maps x -> every joint 0.1 + gain * x."""
    from types import SimpleNamespace
    from geometry_msgs.msg import Pose
    from moveit_msgs.msg import RobotState
    names = [f"j{k}" for k in range(1, 7)]
    start = RobotState()
    start.joint_state.name, start.joint_state.position = list(names), [0.1] * 6
    poses = []
    for k in range(4):
        pose = Pose()
        pose.position.x, pose.orientation.w = first_x + 0.0005 * k, 1.0
        poses.append(pose)
    response = SimpleNamespace(fraction=1.0, start_state=start, solution=RobotTrajectory())
    response.solution.joint_trajectory.joint_names = list(names)
    response.solution.joint_trajectory.points = [JointTrajectoryPoint(positions=[0.1] * 6)]

    class FakeFuture:
        def __init__(self, x):
            self.x = x

    def ik_call(req):
        x = req.ik_request.pose_stamped.pose.position.x
        return FakeFuture(SimpleNamespace(error_code=SimpleNamespace(val=1), solution=SimpleNamespace(
            joint_state=SimpleNamespace(name=list(names), position=[0.1 + x * gain] * 6))))

    def fk_call(req):
        pose = Pose()
        pose.orientation.w = 1.0                                   # the start state's TCP at x = 0
        return FakeFuture(SimpleNamespace(error_code=SimpleNamespace(val=1),
                                          pose_stamped=[SimpleNamespace(pose=pose)]))
    logs = []
    host = SimpleNamespace(
        _ik_client=SimpleNamespace(wait_for_service=lambda timeout_sec: True, call_async=ik_call),
        _fk_client=SimpleNamespace(wait_for_service=lambda timeout_sec: True, call_async=fk_call),
        _wait_for_future=lambda future, timeout, op: future.x,
        get_parameter=lambda name: SimpleNamespace(value="World"),
        _joint_motion_limits=lambda group: {n: {"velocity": 1.0, "acceleration": 2.0, "jerk": 50.0} for n in names},
        get_logger=lambda: SimpleNamespace(warning=logs.append))
    host._start_offset_m = lambda request, state, pose: __import__(
        "construct_robot.nodes.cartesian_path_server", fromlist=["x"]).CartesianPathActionServer._start_offset_m(
        host, request, state, pose)
    request = SimpleNamespace(planning_group="right_manipulator", tcp_speed_m_s=0.004)
    return host, request, poses, response


def test_a_short_leg_starting_a_fraction_of_a_mm_off_the_robot_starts_at_the_robot():
    """2026-11-08 19:33: after the start-touch smooth stop the TCP sat 0.2 mm off the touch-corrected START (the
    wrist > 1 mrad) and the rebuild refused ("the first waypoint is not the start state"). The leg now runs start
    state -> every waypoint, as MoveIt plans it; an offset beyond SHORT_PATH_START_OFFSET_MAX_M is still refused."""
    from construct_robot.nodes.cartesian_path_server import CartesianPathActionServer
    host, request, poses, response = _short_leg_case(0.0002)
    CartesianPathActionServer._rebuild_short_path(host, request, poses, response)
    pts = response.solution.joint_trajectory.points
    assert pts[0].positions == pytest.approx([0.1] * 6)                          # starts at the robot
    assert pts[-1].positions == pytest.approx([0.1 + 0.0017 * 7.0] * 6)          # ends at the last waypoint
    t_end = pts[-1].time_from_start.sec + pts[-1].time_from_start.nanosec * 1e-9
    assert t_end == pytest.approx(0.0017 / 0.004, rel=0.05)                       # 0.2 + 1.5 mm at 4 mm/s
    host, request, poses, response = _short_leg_case(0.003, gain=1.0)             # 3 mm off: not a stop drift
    with pytest.raises(RuntimeError, match="off the first waypoint"):
        CartesianPathActionServer._rebuild_short_path(host, request, poses, response)
