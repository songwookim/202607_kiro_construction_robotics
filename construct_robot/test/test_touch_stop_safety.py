from types import SimpleNamespace
import threading
import time
from unittest.mock import Mock

import pytest
from geometry_msgs.msg import Pose

from construct_robot.gui.weld_action_gui import WeldActionGui, WeldGuiNode
from construct_robot.gui import weld_action_gui
from construct_robot.nodes import weld_runtime_node


def node_stub():
    return SimpleNamespace(
        touch_probe_cancel_event=threading.Event(),
        active_motion_goal=None,
        ui=SimpleNamespace(post=Mock(), log=Mock(), touch_probe_failed=Mock()),
        cancel_controller_goals=Mock(return_value=(True, "canceled")),
        wait_until_arm_stopped=Mock(return_value=True),
        wait_for_robot_idle=Mock(return_value=True),
        switch_arm_controller=Mock(return_value=(True, "switched")),
        request_direct_motion_stop=Mock(return_value=(True, "stopped")),
    )


def test_cancel_stop_keeps_controller_active():
    node = node_stub()
    assert WeldGuiNode._stop_motion_on_touch(node, "right", "probe") == (True, False)
    node.switch_arm_controller.assert_not_called()
    node.request_direct_motion_stop.assert_not_called()


def test_guarded_contact_bounce_keeps_the_first_edge_pose(monkeypatch):
    first, second = object(), object()
    node = SimpleNamespace(active_touch_probe=None, active_touch_guard=("right", "start touch"),
                           fastech_touch_input_state=False, node_touch_input_states={"left": False, "right": False},
                           touch_guard_triggered=threading.Event(), touch_guard_use_joint_edge=False,
                           _current_tcp_pose=Mock(side_effect=[first, second]), stop_touch_guarded_motion=Mock(),
                           ui=SimpleNamespace(post=Mock(), update_touch_input=Mock()))
    worker = Mock()
    factory = Mock(return_value=worker)
    monkeypatch.setattr(weld_runtime_node.threading, "Thread", factory)
    for value in (True, False, True):
        WeldGuiNode.update_fastech_touch_input(node, value)
    assert node.touch_guard_edge_pose is first
    node._current_tcp_pose.assert_called_once()
    factory.assert_called_once()
    worker.start.assert_called_once()


@pytest.mark.parametrize("stale", [False, True])
def test_flat_plate_contact_stops_before_fk_and_uses_the_di0_joint_sample(monkeypatch, stale):
    node = object.__new__(WeldGuiNode)
    node.node_touch_input_states = {"right": False, "left": False}
    node.fastech_touch_input_state = False
    node.active_touch_probe = node.active_touch_guard = None
    node.touch_guard_triggered = threading.Event()
    node.touch_guard_stop_complete = threading.Event()
    node.measured_joint_snapshot_lock = threading.Lock()
    node.ui = SimpleNamespace(post=Mock(), update_touch_input=Mock(), log=Mock())
    node.plate_cartesian_motion_client = object()
    node.cartesian_motion_client = object()
    node.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=100_000_000_000))
    node.get_parameter = lambda _: SimpleNamespace(value=250.0)
    node._current_tcp_pose = Mock()
    now = time.monotonic()
    names = [f"right_manipulator_joint{i}" for i in range(1, 7)]
    values = [i * .01 for i in range(6)]
    edge_sample = {"received_monotonic": now, "stamp_sec": 99.5 if stale else 99.98,
                   "positions": dict(reversed(list(zip(names, values, strict=True))))}
    node.measured_joint_snapshots = {"right": edge_sample}
    pose = Pose()
    pose.orientation.w = 1.0
    node._fk_pose_for_joints = Mock(return_value=pose)
    node.stop_touch_guarded_motion = Mock()
    worker = Mock()
    monkeypatch.setattr(weld_runtime_node.threading, "Thread", Mock(return_value=worker))

    def send(_client, _goal, _label, **_kw):
        node.update_fastech_touch_input(True)
        worker.start.assert_called_once()
        node._fk_pose_for_joints.assert_not_called()
        node.measured_joint_snapshots["right"] = {**edge_sample, "positions": dict.fromkeys(names, 1.0)}
        node.touch_guard_stop_complete.set()
        node.touch_guard_stop_success = True
        return SimpleNamespace(success=False, message="canceled")

    node._send_action_goal_and_wait = send
    step = {"planning_group": "right_manipulator", "interpolation_step": .002, "velocity_scale": .2,
            "points": (pose, pose), "touch_guard": True, "plate_groove_entry": True, "continue_after_touch": True}
    success, message = node.run_sequence_cartesian_motion(step, True)
    assert "stopped by Fastech DI0" in message
    node._current_tcp_pose.assert_not_called()
    if stale:
        assert not success and node.touch_guard_edge_pose is None and "500 ms" in message
        node._fk_pose_for_joints.assert_not_called()
    else:
        assert success and node.touch_guard_edge_pose is pose and "관절 FK" in message
        node._fk_pose_for_joints.assert_called_once_with("right_manipulator", names, values)


def test_deactivation_stop_does_not_repeat_direct_stop():
    node = node_stub()
    node.wait_until_arm_stopped.side_effect = [False, True]
    assert WeldGuiNode._stop_motion_on_touch(node, "right", "probe") == (True, True)
    node.switch_arm_controller.assert_called_once_with("right", False)
    node.request_direct_motion_stop.assert_not_called()


def test_direct_stop_remains_available_if_deactivation_does_not_stop():
    node = node_stub()
    node.wait_until_arm_stopped.side_effect = [False, False, True]
    assert WeldGuiNode._stop_motion_on_touch(node, "right", "probe") == (True, True)
    node.request_direct_motion_stop.assert_called_once_with("right")


@pytest.mark.parametrize("stationary,idle", [(False, True), (True, False)])
def test_restore_requires_standstill_and_idle(stationary, idle):
    node = node_stub()
    node.wait_until_arm_stopped.return_value = stationary
    node.wait_for_robot_idle.return_value = idle
    assert not WeldGuiNode.restore_touch_controller(node, "right")[0]
    node.switch_arm_controller.assert_not_called()


def test_restore_after_confirmed_idle():
    node = node_stub()
    assert WeldGuiNode.restore_touch_controller(node, "right")[0]
    node.switch_arm_controller.assert_called_once_with("right", True)


def test_failed_probe_stop_does_not_reactivate_or_capture():
    node = node_stub()
    node.active_touch_probe = ("right", "wall", "right_manipulator", None, .01, .001)
    node._stop_motion_on_touch = Mock(return_value=(False, True))
    node._current_tcp_pose = Mock()
    WeldGuiNode._stop_touch_probe_and_capture_locked(node)
    assert node.active_touch_probe is None
    assert node.touch_probe_controller_deactivated
    node.switch_arm_controller.assert_not_called()
    node._current_tcp_pose.assert_not_called()


@pytest.mark.parametrize("canceled", [False, True])
def test_retract_uses_fresh_pose_and_honors_stop(monkeypatch, canceled):
    node = node_stub()
    node.ui.touch_probe_return_finished = Mock()
    # Normal capture disarms detection too; None is NOT a cancellation.
    node.active_touch_probe = object()
    node.touch_probe_stop_requested = threading.Event()
    WeldGuiNode.clear_touch_probe(node, cancel_return=canceled)
    node.touch_probe_controller_deactivated = True
    node.restore_touch_controller = Mock(return_value=(True, "restored"))
    current, old_contact, start = object(), object(), object()
    node._path_start_tcp_pose = Mock(return_value=current)
    node.run_sequence_cartesian_motion = Mock(return_value=(True, "returned"))
    waypoints = Mock(return_value=[])
    monkeypatch.setattr(weld_runtime_node, "linear_pose_waypoints", waypoints)
    WeldGuiNode.return_touch_probe(
        node, "right_manipulator", old_contact, start, .01, .001, "wall", 0,
    )
    if canceled:
        node.restore_touch_controller.assert_not_called()
        node.run_sequence_cartesian_motion.assert_not_called()
    else:
        waypoints.assert_called_once_with(current, start, 2)
        node.run_sequence_cartesian_motion.assert_called_once()


def test_stop_after_normal_capture_cancels_pending_return():
    node = node_stub()
    node.touch_probe_stop_requested = threading.Event()
    pending_return = node.touch_probe_cancel_event
    WeldGuiNode.clear_touch_probe(node, cancel_return=False)
    assert not pending_return.is_set()
    WeldGuiNode.clear_touch_probe(node)
    assert pending_return.is_set()


def test_stop_during_dwell_prevents_controller_restore(monkeypatch):
    node = node_stub()
    node.ui.touch_probe_return_finished = Mock()
    node.restore_touch_controller = Mock()
    node.run_sequence_cartesian_motion = Mock()
    node.touch_probe_stop_requested = threading.Event()
    node.touch_probe_controller_deactivated = True
    monkeypatch.setattr(weld_action_gui.time, "sleep", lambda _: WeldGuiNode.clear_touch_probe(node))
    WeldGuiNode.return_touch_probe(node, "right_manipulator", None, None, .01, .001, "wall", .7)
    node.restore_touch_controller.assert_not_called()
    node.run_sequence_cartesian_motion.assert_not_called()


def test_operator_motion_stop_does_not_change_touch_enable_output():
    node = node_stub()
    node.ui._set_fastech_output_sync = Mock()
    node.ui.sequence_hard_stop_finished = Mock()
    WeldGuiNode.stop_sequence_equipment(node, ())
    node.ui._set_fastech_output_sync.assert_not_called()


def test_delete_all_sequence_steps_resets_builder(monkeypatch):
    gui = SimpleNamespace(
        sequence_running=False,
        sequence_steps=[{"type": "sleep"}, {"type": "sleep"}],
        sequence_parallel_slot=SimpleNamespace(set=Mock()),
        sequence_status=SimpleNamespace(configure=Mock()),
        refresh_sequence_table=Mock(),
        log=Mock(),
        error=Mock(),
    )
    monkeypatch.setattr(weld_action_gui.messagebox, "askyesno", lambda *_args: True)
    WeldActionGui.delete_all_sequence_steps(gui)
    assert gui.sequence_steps == []
    gui.sequence_parallel_slot.set.assert_called_once_with(1)
    gui.refresh_sequence_table.assert_called_once_with()


def test_path_start_uses_fk_of_joints_measured_after_the_request():
    """A stale TF TCP made cleaner moves first swing back 6-18 mm."""
    node = object.__new__(WeldGuiNode)
    node.measured_joint_snapshot_lock = threading.Lock()
    names = [f"right_manipulator_joint{i}" for i in range(1, 7)]
    node.measured_joint_snapshots = {"right": {
        "positions": dict(zip(names, [0.1] * 6)), "received_monotonic": 0.0, "stamp_sec": 0.0}}
    clock = SimpleNamespace(t=100.0)
    node.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=int(clock.t * 1e9)))
    node.get_logger = lambda: Mock()
    fk_pose = object()
    node._fk_pose_for_joints = Mock(return_value=fk_pose)
    node._current_tcp_pose = Mock(return_value="tf")

    def fresh_sample_arrives():
        time.sleep(0.05)
        node.measured_joint_snapshots["right"] = {
            "positions": dict(zip(names, [0.2] * 6)), "received_monotonic": 0.0, "stamp_sec": 100.01}

    threading.Thread(target=fresh_sample_arrives).start()
    assert WeldGuiNode._path_start_tcp_pose(node, "right_manipulator") is fk_pose
    assert list(node._fk_pose_for_joints.call_args.args[2]) == [0.2] * 6  # old sample ignored
    node._current_tcp_pose.assert_not_called()


def test_path_start_falls_back_to_tf_without_fresh_joints():
    node = object.__new__(WeldGuiNode)
    node.measured_joint_snapshot_lock = threading.Lock()
    node.measured_joint_snapshots = {}
    node.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=0))
    node.get_logger = lambda: Mock()
    node._current_tcp_pose = Mock(return_value="tf")
    assert WeldGuiNode._path_start_tcp_pose(node, "right_manipulator", timeout=0.05) == "tf"


def test_a_cancel_that_finds_no_goal_and_a_creeping_arm_escalate_to_the_controller_stop():
    """2026-11-12 02:30: cancel answered goals_canceling=0 (the search goal was dispatched after the edge) and the
    0.5 mm/s search passed the per-sample standstill check; the stop ladder now repeats the cancel and checks drift."""
    node = node_stub()
    node.cancel_controller_goals = Mock(return_value=(True, "return_code=0 · goals_canceling=0"))
    node.wait_until_arm_stopped = Mock(side_effect=lambda arm, timeout=3.0, max_drift_rad=None, **_k:
                                       max_drift_rad is None)               # creeping: only the drift check sees it
    WeldGuiNode._stop_motion_on_touch(node, "right", "start touch")
    assert node.cancel_controller_goals.call_count == 1 + weld_runtime_node.TOUCH_CANCEL_REPEATS
    assert node.wait_until_arm_stopped.call_args_list[0].kwargs["max_drift_rad"] == \
        weld_runtime_node.TOUCH_STANDSTILL_DRIFT_RAD
    node.switch_arm_controller.assert_called_once_with("right", False)       # escalated


def _creeping_node(step_rad):
    names = tuple(sorted(weld_runtime_node.CONTROLLED_JOINT_NAMES["right"]))
    node = SimpleNamespace(latest_joint_positions={n: 0.0 for n in names},
                           last_measured_joints_at={"right": time.monotonic()})
    stop = threading.Event()

    def creep():
        while not stop.wait(.02):
            node.latest_joint_positions[names[0]] += step_rad
            node.last_measured_joints_at["right"] = time.monotonic()
    threading.Thread(target=creep, daemon=True).start()
    return node, stop


def test_standstill_with_drift_check_sees_a_slow_steady_motion():
    node, stop = _creeping_node(1.2e-5)            # ~0.5 mm/s at the TCP: below the 2e-5 per-sample limit
    try:
        assert WeldGuiNode.wait_until_device_stopped(node, "right", timeout=.8) is True          # the old check
        assert WeldGuiNode.wait_until_device_stopped(node, "right", timeout=.8, max_drift_rad=5e-5) is False
    finally:
        stop.set()
    node, stop = _creeping_node(0.0)
    try:
        assert WeldGuiNode.wait_until_device_stopped(node, "right", timeout=.8, max_drift_rad=5e-5) is True
    finally:
        stop.set()


def test_a_settling_arm_keeps_the_controller_active():
    """2026-11-23: the servo settle after the cancel passes as stopped (no advance along the approach) - no
    controller deactivation (its switch kicked the arm 1 mrad: the jerk at contact)."""
    node = node_stub()
    node.wait_until_arm_stopped.return_value = False
    node.wait_until_arm_settled = Mock(return_value=(True, "settling, no advance along the approach"))
    assert WeldGuiNode._stop_motion_on_touch(node, "right", "probe") == (True, False)
    node.switch_arm_controller.assert_not_called()
    node.request_direct_motion_stop.assert_not_called()
    node.wait_until_arm_settled.return_value = (False, "not stopped")
    assert WeldGuiNode._stop_motion_on_touch(node, "right", "probe")[1] is True      # still the fallback
    node.switch_arm_controller.assert_called_once_with("right", False)


def test_the_settle_wait_reads_the_recorded_joint_history(monkeypatch):
    """The real wait: history samples settling back against the approach pass within the timeout."""
    import collections
    u = (0.0, 1.0, 0.0, 0.0, 0.0, 0.0)
    now = time.monotonic()
    history = collections.deque([(now - 0.5 + i * 0.008, (0.0, 0.002 * (i * 0.008), 0, 0, 0, 0)) for i in range(60)])
    names = sorted(weld_runtime_node.CONTROLLED_JOINT_NAMES["right"])
    node = SimpleNamespace(measured_joint_snapshot_lock=threading.Lock(), measured_joint_history={"right": history},
                           last_measured_joints_at={"right": now}, latest_joint_positions={n: 0.0 for n in names})
    node._joint_history = lambda arm: WeldGuiNode._joint_history(node, arm)
    t_touch = time.monotonic()

    def tick():                                               # the arm creeps back 0.2 mrad/s (fresh samples)
        t = time.monotonic()
        history.append((t, (0.0, 0.00095 - 0.0002 * (t - t_touch), 0, 0, 0, 0)))
        node.last_measured_joints_at["right"] = t
        node.latest_joint_positions[names[1]] += 3e-5             # never a strict standstill
    monkeypatch.setattr(weld_runtime_node.time, "sleep", lambda s: (tick(), time_sleep(0.01)))
    ok, how = WeldGuiNode.wait_until_arm_settled(node, "right", u, t_touch, timeout=1.5)
    assert ok and "no advance" in how


time_sleep = time.sleep
