"""Delayed ROS responses are simulated with futures; no ROS graph is started."""

from concurrent.futures import Future
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from construct_robot.nodes.action_call import ActionCall, wait_for_future
from construct_robot.nodes.weld_runtime_node import WeldGuiNode


def pending_action():
    accepted, result = Future(), Future()
    handle = SimpleNamespace(accepted=True, cancel_goal_async=Mock(),
                             get_result_async=lambda: result)
    client = SimpleNamespace(wait_for_server=lambda **kw: True,
                             send_goal_async=Mock(return_value=accepted))
    return client, accepted, result, handle


def test_late_acceptance_after_timeout_is_canceled_without_reclaiming_motion():
    client, accepted, _result, handle = pending_action()
    owner = Mock()
    call = ActionCall("motion", owner)
    call.send(client, object())
    with pytest.raises(TimeoutError, match="goal response"):
        call.wait(0, 0)
    assert not accepted.cancelled()  # handle response is still required
    accepted.set_result(handle)
    handle.cancel_goal_async.assert_called_once()
    owner.assert_not_called()


def test_execution_timeout_cancels_and_ignores_late_result():
    client, accepted, result, handle = pending_action()
    call = ActionCall("motion")
    call.send(client, object())
    accepted.set_result(handle)
    with pytest.raises(TimeoutError):
        call.wait(0, 0)
    result.set_result(SimpleNamespace(result="late success"))
    handle.cancel_goal_async.assert_called_once()


def test_stop_during_server_discovery_prevents_submission():
    client, *_ = pending_action()
    call = ActionCall("motion")
    call.cancel()
    with pytest.raises(RuntimeError, match="canceled before"):
        call.send(client, object())
    client.send_goal_async.assert_not_called()


def test_stop_before_acceptance_cancels_pending_runtime_motion():
    client, accepted, result, handle = pending_action()
    submitted = threading.Event()
    client.send_goal_async.side_effect = lambda *a, **k: (submitted.set(), accepted)[1]
    node = SimpleNamespace(active_motion_goal=None, ui=SimpleNamespace(post=Mock(), log=Mock()))
    completed = []
    worker = threading.Thread(target=lambda: completed.append(
        WeldGuiNode._send_action_goal_and_wait(node, client, object(), "motion")))
    worker.start()
    try:
        assert submitted.wait(1)
        WeldGuiNode.cancel_active_motion(node)
        accepted.set_result(handle)
        handle.cancel_goal_async.assert_called_once()
        assert node.active_motion_goal is None
        result.set_result(SimpleNamespace(result="canceled"))
        worker.join(1)
        assert completed == ["canceled"]
        assert not node._motion_action_calls
    finally:
        if not result.done():
            result.set_result(SimpleNamespace(result="cleanup"))
        worker.join(1)


@pytest.mark.parametrize("mode", ["sequence", "posture"])
def test_hbeam_runtime_allows_only_the_active_motion_owner(mode):
    from construct_robot.application.hbeam_sensing import hbeam_motion_scope
    from construct_robot.gui.hbeam_sensing_panel import HBeamSensingPanel

    client, accepted, result, handle = pending_action()
    accepted.set_result(handle)
    result.set_result(SimpleNamespace(result="planned"))
    owner = object()
    runner = SimpleNamespace(active=mode == "sequence", scan_based=True, motion_owner=owner)
    sensing = HBeamSensingPanel.__new__(HBeamSensingPanel)
    sensing.gui = SimpleNamespace(hbeam_sequence_panel=runner)
    sensing.step = None
    sensing.posture_busy = mode == "posture"
    sensing._posture_motion_owner = owner if sensing.posture_busy else None
    node = SimpleNamespace(active_motion_goal=None, ui=SimpleNamespace(hbeam_sensing_panel=sensing))

    def send():
        return WeldGuiNode._send_action_goal_and_wait(node, client, object(), "H-beam motion")

    with pytest.raises(RuntimeError, match="H-beam workflow"):
        send()
    assert sensing.jog_blocked
    with hbeam_motion_scope(owner):
        assert send() == "planned"
        sensing.step = "run"
        with pytest.raises(RuntimeError, match="H-beam workflow"):
            send()
        sensing.step = None
        sensing.posture_busy = runner.active = False
        with pytest.raises(RuntimeError, match="H-beam workflow"):
            send()
    client.send_goal_async.assert_called_once()
    assert send() == "planned"


def test_future_wait_wakes_on_callback_and_propagates_error():
    future = Future()
    future.set_result(42)
    assert wait_for_future(future, 0, "RPC") == 42
    failed = Future()
    failed.set_exception(ValueError("bad response"))
    with pytest.raises(ValueError, match="bad response"):
        wait_for_future(failed, 0, "RPC")
    with pytest.raises(RuntimeError, match="timed out"):
        wait_for_future(Future(), 0, "RPC")


def test_hbeam_wait_prefers_the_taught_seed_and_checks_state():
    names = [f"right_manipulator_joint{i}" for i in range(1, 7)]
    step = dict(joint_names=names, positions=[.1] * 6, planning_group="right_manipulator",
                tcp_pose=object(), pose_label="START WAIT")
    node = SimpleNamespace(_cleaner_corrected_joint_target=Mock(return_value=[.2] * 6),
                           check_state_validity=Mock(return_value=(True, [], [])))
    assert WeldGuiNode.resolve_hbeam_wait(node, step, dict.fromkeys(names, 0.)) == pytest.approx([.2] * 6)
    node._cleaner_corrected_joint_target.assert_called_once_with(
        dict(step, positions=(.1,) * 6), step["tcp_pose"], timeout_s=.45, avoid_collisions=True)
    node.check_state_validity.assert_called_once()


def test_hbeam_wait_reports_contacts_without_returning_the_unfiltered_solution():
    names = [f"right_manipulator_joint{i}" for i in range(1, 7)]
    step = dict(joint_names=names, positions=[.1] * 6, planning_group="right_manipulator",
                tcp_pose=object(), pose_label="START WAIT")

    def solve(_step, _pose, *, timeout_s, avoid_collisions=True):
        assert timeout_s == .45
        if avoid_collisions:
            raise RuntimeError("MoveIt IK -31")
        return [.2] * 6

    node = SimpleNamespace(_cleaner_corrected_joint_target=Mock(side_effect=solve),
                           check_state_validity=Mock(return_value=(False, ["H형강 ↔ 브라켓 2.4 mm"], [])))
    with pytest.raises(RuntimeError, match="START WAIT 충돌 · H형강 ↔ 브라켓"):
        WeldGuiNode.resolve_hbeam_wait(node, step, dict.fromkeys(names, 0.))
    assert node._cleaner_corrected_joint_target.call_count == 4
    node.check_state_validity.assert_called_once()


def test_hbeam_endpoint_wait_can_resolve_without_collision_filter():
    names = [f"right_manipulator_joint{i}" for i in range(1, 7)]
    step = dict(joint_names=names, positions=[.1] * 6, planning_group="right_manipulator",
                tcp_pose=object(), pose_label="START WAIT", hbeam_endpoint_no_collision=True)
    node = SimpleNamespace(_cleaner_corrected_joint_target=Mock(return_value=[.2] * 6),
                           check_state_validity=Mock())
    assert WeldGuiNode.resolve_hbeam_wait(node, step, dict.fromkeys(names, 0.)) == pytest.approx([.2] * 6)
    assert node._cleaner_corrected_joint_target.call_args.kwargs["avoid_collisions"] is False
    node.check_state_validity.assert_not_called()


def test_hbeam_endpoint_plan_is_never_reused_by_the_regular_cartesian_action():
    from construct_robot.nodes.cartesian_path_server import CartesianPathActionServer as Server

    server = SimpleNamespace(_approved_plan_lock=threading.Lock(), _approved_plans={}, plan_signature=lambda _: "path")
    request = object()
    Server.approve_plan(server, request, "endpoint trajectory", avoid_collisions=False)
    with pytest.raises(RuntimeError, match="No matching approved plan"):
        Server.approved_plan(server, request)
    Server.approve_plan(server, request, "regular trajectory")
    assert Server.approved_plan(server, request, avoid_collisions=False) == "endpoint trajectory"
    Server.consume_approved_plan(server, avoid_collisions=False)
    assert Server.approved_plan(server, request) == "regular trajectory"

def test_cartesian_cancel_before_execute_registration_prevents_moveit_send():
    from moveit_msgs.msg import RobotTrajectory
    from construct_robot.nodes.cartesian_path_server import CartesianPathActionServer
    client, *_ = pending_action()
    parent = SimpleNamespace(goal_id=SimpleNamespace(uuid=[1] * 16), is_cancel_requested=False)
    server = SimpleNamespace(
        _execute_handle_lock=threading.Lock(), _execute_calls={},
        _canceled_execute_goals=set(), _execute_client=client,
        get_logger=lambda: Mock())
    # The cancel callback runs before rclpy updates the parent goal's state.
    CartesianPathActionServer.cancel_callback(server, parent)
    with pytest.raises(RuntimeError, match="canceled before"):
        CartesianPathActionServer.execute_moveit_trajectory(server, RobotTrajectory(), parent)
    client.send_goal_async.assert_not_called()
    assert not server._execute_calls


def test_cartesian_cancel_is_scoped_to_its_parent_goal():
    from construct_robot.nodes.cartesian_path_server import CartesianPathActionServer
    calls = {bytes([i] * 16): ActionCall(f"goal {i}") for i in (1, 2)}
    for call in calls.values():
        call.handle = SimpleNamespace(cancel_goal_async=Mock())
    server = SimpleNamespace(
        _execute_handle_lock=threading.Lock(), _execute_calls=calls,
        _canceled_execute_goals=set(), get_logger=lambda: Mock())
    parent = SimpleNamespace(goal_id=SimpleNamespace(uuid=[1] * 16))
    CartesianPathActionServer.cancel_callback(server, parent)
    calls[bytes([1] * 16)].handle.cancel_goal_async.assert_called_once()
    calls[bytes([2] * 16)].handle.cancel_goal_async.assert_not_called()


@pytest.mark.parametrize("approved", [True, False])
def test_executing_the_approved_weld_plan_skips_the_preview(approved):
    """Markers and PLAN PREVIEW feedback were published when the plan was approved before ARC ON; repeating
    them for a 600-waypoint weave parked the torch ~0.8 s at the weld start (2026-10-15)."""
    from geometry_msgs.msg import Pose
    from moveit_msgs.msg import RobotTrajectory
    from construct_robot.nodes.cartesian_path_server import CartesianPathActionServer
    waypoints = []
    for i in range(50):
        p = Pose()
        p.position.y, p.orientation.w = 0.004 * i, 1.0
        waypoints.append(p)
    request = SimpleNamespace(waypoints=waypoints, visualize_path=True, execute_requested=True, planning_group="right_manipulator",
                              reuse_approved_plan=approved, interpolation_step=0.001, tcp_speed_m_s=0.0,
                              velocity_scale=0.3, linear_motion_profile=False)
    plan = SimpleNamespace(fraction=1.0, solution=RobotTrajectory())
    handle = SimpleNamespace(request=request, is_cancel_requested=False, publish_feedback=Mock(),
                             succeed=Mock(), abort=Mock(), canceled=Mock())
    params = {"use_moveit": True, "execute_motion": True}
    server = SimpleNamespace(
        publish_weld_markers=Mock(), get_parameter=lambda name: SimpleNamespace(value=params[name]),
        approved_plan=Mock(return_value=plan), plan_with_moveit=Mock(return_value=plan),
        consume_approved_plan=Mock(), approve_plan=Mock(), get_logger=lambda: Mock(),
        _requested_start_state=lambda request: None,
        execute_moveit_trajectory=Mock(return_value=SimpleNamespace(error_code=SimpleNamespace(val=1))))
    result = CartesianPathActionServer._execute_callback(server, handle)
    assert result.success
    server.execute_moveit_trajectory.assert_called_once()
    assert server.publish_weld_markers.called is (not approved)
    assert handle.publish_feedback.called is (not approved)
    assert len(result.sampled_path) >= len(waypoints) - 1                 # the result keeps the sampled path
