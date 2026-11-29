"""Synchronous service wrappers preserve their contracts without a ROS graph."""

from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from geometry_msgs.msg import Pose

from construct_robot.nodes import action_call
from construct_robot.nodes.weld_runtime_node import WeldGuiNode


@pytest.mark.parametrize(("pose_name", "label"), [("weld_start", "START"), ("weld_end", "GOAL")])
def test_corrected_p1_rejects_a_colliding_goal_before_cartesian_planning(pose_name, label):
    contact = "hongik_hbeam_link <-> hongik_welding_wire_link 3.7 mm"
    node = SimpleNamespace(
        initial_planned_trajectory=object(),
        initial_planned_target=object(),
        validate_named_pose_recall=Mock(),
        check_state_validity=Mock(return_value=(False, [contact], [])),
        _plan_named_tcp_linear=Mock(),
        ui=SimpleNamespace(post=Mock(), error=Mock()),
    )
    names = tuple(f"right_manipulator_joint{i}" for i in range(1, 7))
    positions = (0.0,) * len(names)
    WeldGuiNode.plan_initial_state(node, "right_manipulator", names, positions, .1, pose_name, Pose(),
                                   hbeam_p1_position="3G")
    node.check_state_validity.assert_called_once_with("right_manipulator", names, positions, timeout=2.0)
    node.ui.post.assert_called_once_with(node.ui.error, f"3G P1 {label} 보정 목표 자세 충돌 · {contact}")
    node._plan_named_tcp_linear.assert_not_called()
    assert node.initial_planned_trajectory is None
    assert node.initial_planned_target is None


def test_unchanged_io_skips_render_but_keeps_robot_feedback_fresh(monkeypatch):
    from construct_robot.nodes import weld_runtime_node

    node = object.__new__(WeldGuiNode)
    node.latest_robot_motion_state = {}
    node.last_motion_state_at = {}
    node.legacy_node_touch_input_states = {}
    node.legacy_node_digital_outputs = {}
    node.expect_robot_feedback = {"right": True}
    node.last_robot_feedback_at = {}
    node.robot_feedback_seen = {}
    node.ui = SimpleNamespace(post_latest=Mock(), update_control_box_io=Mock())
    message = SimpleNamespace(robot_state=1, digital_in=[False] * 16, digital_out=[False] * 16)
    monkeypatch.setattr(weld_runtime_node.time, "monotonic", lambda: 1.0)
    node._system_state(message, "right")
    monkeypatch.setattr(weld_runtime_node.time, "monotonic", lambda: 2.0)
    message.robot_state = 3
    node._system_state(message, "right")
    node.ui.post_latest.assert_called_once()
    assert node.latest_robot_motion_state["right"] == 3
    assert node.last_motion_state_at["right"] == 2.0
    assert node.last_robot_feedback_at["right"] == 2.0
    message.digital_in[8] = True
    node._system_state(message, "right")
    assert node.ui.post_latest.call_count == 2
    assert node.legacy_node_touch_input_states["right"]


@pytest.fixture(params=("generic", "equipment", "legacy", "cancel", "stop", "switch"))
def service_case(request):
    response = SimpleNamespace(success=True, message="ack", ok=True,
                               return_code=0, goals_canceling=[object()])
    future = Future()
    future.set_result(response)
    client = SimpleNamespace(wait_for_service=Mock(return_value=True),
                             call_async=Mock(return_value=future))
    node = SimpleNamespace(
        legacy_digital_output_client=client, legacy_node_digital_outputs={"right": [True]},
        joint_trajectory_cancel_clients={"right": client}, move_stop_clients={"right": client},
        controller_switch_client=client, wait_for_controller_state=Mock(return_value=True),
    )
    cases = {
        "generic": (lambda: WeldGuiNode._call_service_sync(client, object(), "/test"),
                    "ack", "ROS service timeout: /test", 1.0, 3.0),
        "equipment": (lambda: WeldGuiNode._call_service_and_wait(client, object(), "equipment"),
                      "ack", "equipment timed out", 2.0, 10.0),
        "legacy": (lambda: WeldGuiNode._set_legacy_digital_output_sync(node, 0, True),
                   "ack · system_state confirmed", "RBPodo digital output command timed out", 2.0, 3.0),
        "cancel": (lambda: WeldGuiNode.cancel_controller_goals(node, "right"),
                   "return_code=0 · goals_canceling=1", "cancel response timed out", 0.25, 1.0),
        "stop": (lambda: WeldGuiNode.request_direct_motion_stop(node, "right"),
                 "controlled move_stop completed", "service response timed out", 0.25, 3.0),
        "switch": (lambda: WeldGuiNode.switch_arm_controller(node, "right", True),
                   "right_manipulator_controller activated",
                   "right_manipulator_controller switch timed out", 0.5, 4.0),
    }
    return client, node, response, cases[request.param]


def test_service_response_contract_and_discovery_timeout(service_case):
    client, _node, _response, (invoke, success, _timeout, discovery_s, _) = service_case
    assert invoke() == (True, success)
    client.wait_for_service.assert_called_once_with(timeout_sec=discovery_s)
    client.call_async.assert_called_once()


def test_service_future_exception_is_reported(service_case):
    client, node, _response, (invoke, *_) = service_case
    failed = Future()
    failed.set_exception(ValueError("bad reply"))
    client.call_async.return_value = failed
    assert invoke() == (False, "bad reply")
    node.wait_for_controller_state.assert_not_called()


def test_service_deadline_and_message_are_preserved(service_case, monkeypatch):
    client, node, _response, (invoke, _, timeout_message, _, response_s) = service_case
    client.call_async.return_value = Future()
    completed = SimpleNamespace(set=Mock(), wait=Mock(return_value=False))
    monkeypatch.setattr(action_call.threading, "Event", lambda: completed)
    assert invoke() == (False, timeout_message)
    completed.wait.assert_called_once_with(response_s)
    node.wait_for_controller_state.assert_not_called()


def test_unavailable_service_never_submits_a_request(service_case):
    client, _node, _response, (invoke, *_) = service_case
    client.wait_for_service.return_value = False
    success, message = invoke()
    assert not success and "unavailable" in message
    client.call_async.assert_not_called()


def test_controller_switch_still_requires_readback():
    future = Future()
    future.set_result(SimpleNamespace(ok=True))
    client = SimpleNamespace(wait_for_service=lambda **_: True,
                             call_async=Mock(return_value=future))
    node = SimpleNamespace(controller_switch_client=client,
                           wait_for_controller_state=Mock(return_value=False))
    assert WeldGuiNode.switch_arm_controller(node, "right", False) == (
        False, "right_manipulator_controller did not report inactive after switch",
    )
    node.wait_for_controller_state.assert_called_once_with(
        "right_manipulator_controller", "inactive",
    )


def test_system_state_raw_callback_decodes_one_in_n():
    """The GUI takes system_state serialized and decodes 1 in N (operator 2026-11-29: GUI CPU)."""
    from types import SimpleNamespace
    from rclpy.serialization import serialize_message
    from rbpodo_msgs.msg import SystemState
    from construct_robot.nodes import weld_runtime_node as runtime

    seen = []
    host = SimpleNamespace(_system_state=lambda message, arm: seen.append((arm, int(message.robot_state))))
    callback = runtime.WeldGuiNode._system_state_raw_callback(host, "right", decimation=5)
    message = SystemState()
    message.robot_state = 1
    for _ in range(11):
        callback(serialize_message(message))
    assert seen == [("right", 1)] * 3
