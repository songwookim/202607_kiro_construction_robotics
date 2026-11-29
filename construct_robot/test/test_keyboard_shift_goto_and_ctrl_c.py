"""Shift + teaching key moves to the taught pose; Ctrl+C is the software EMERGENCY STOP (operator 2026-11-12)."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from construct_robot.gui import weld_action_gui as gui_module
from construct_robot.gui.weld_action_gui import KEYBOARD_GO_TO_POSES, TEACHING_POSES, WeldActionGui


def _var(value):
    box = {"v": value}
    return SimpleNamespace(get=lambda: box["v"], set=lambda v: box.__setitem__("v", v))


def _host():
    host = SimpleNamespace(
        sequence_running=False, keyboard_teaching_capture_in_progress=False, keyboard_velocity_switching=False,
        taught_robot_poses={name: ("right_manipulator", (), (), None) for name in KEYBOARD_GO_TO_POSES.values()},
        planning_group=_var("right_manipulator"), teaching_pose_name=_var(""), teaching_pose_changed=Mock(),
        keyboard_jog_enabled=_var(True), keyboard_jog_enable_changed=Mock(), log=Mock(), plan_initial_state=Mock(),
        execute_initial_plan=Mock(), _refresh_initial_position_controls=Mock(), pipeline_result=Mock(),
        initial_plan_ready=False)
    host._selected_teaching_pose_name = lambda: next(
        name for name, label in TEACHING_POSES.items() if label == host.teaching_pose_name.get())
    host.points, host._selected_robot_connected = [], lambda: True
    host.plan_button = host.execute_button = SimpleNamespace(configure=Mock())
    host.error = WeldActionGui.error.__get__(host)                    # the real error(): ends a Shift move
    for name in ("_keyboard_go_to_active", "_keyboard_go_to_plan"):
        setattr(host, name, getattr(WeldActionGui, name).__get__(host))
    return host


def test_shift_key_turns_teaching_off_plans_executes_and_turns_it_back_on():
    host = _host()
    assert WeldActionGui._keyboard_go_to_taught_pose(host, "j") == "break"
    assert host.teaching_pose_name.get() == TEACHING_POSES["weld_end"]
    assert host.keyboard_jog_enabled.get() is False and host.keyboard_jog_enable_changed.called
    host._after_keyboard_disabled()                                   # Keyboard Teaching switched off
    host.plan_initial_state.assert_called_once()
    # plan ready -> execute
    host.initial_joint_state = ("right_manipulator", (), ())
    host.velocity_percent = _var(14.0)
    WeldActionGui.initial_position_plan_ready(host, "right_manipulator", (), 0.14, "plan shown")
    host.execute_initial_plan.assert_called_once()
    WeldActionGui.initial_position_execution_finished(host, "reached")
    assert host.keyboard_jog_enabled.get() is True and host._keyboard_go_to is None


def test_a_manual_plan_after_an_aborted_shift_move_is_not_executed():
    host = _host()
    WeldActionGui._keyboard_go_to_taught_pose(host, "o")
    host.error("Taught-pose plan was rejected")                      # any error ends the Shift move
    host.initial_joint_state = ("right_manipulator", (), ())
    host.velocity_percent = _var(14.0)
    WeldActionGui.initial_position_plan_ready(host, "right_manipulator", (), 0.14, "plan shown")
    host.execute_initial_plan.assert_not_called()


def test_shift_key_refuses_an_untaught_pose_or_a_running_sequence():
    host = _host()
    host.taught_robot_poses["weld_finish"] = None
    host.error = Mock()
    assert WeldActionGui._keyboard_go_to_taught_pose(host, "l") == "break"
    host.error.assert_called_once()
    host.keyboard_jog_enable_changed.assert_not_called()
    host.sequence_running = True
    WeldActionGui._keyboard_go_to_taught_pose(host, "i")
    host.keyboard_jog_enable_changed.assert_not_called()


@pytest.mark.parametrize(("source", "active_posture", "expected"), [
    ("/runs/saved/weld_pass_1.json", None, {"hbeam_p1_position": "3G"}),
    ("/runs/saved/weld_pass_1.json", {"name": "hbeam_p1"}, {}),
    ("/runs/saved/weld_pass_2.json", None, {}),
])
def test_named_endpoint_plan_checks_the_applied_hbeam_p1(monkeypatch, source, active_posture, expected):
    host = _host()
    host._keyboard_off_then = lambda *_: False
    host.welding_position = "3G"
    host.teaching_pose_name.set(TEACHING_POSES["weld_start"])
    host.initial_joint_state = ("right_manipulator", (), ())
    host.velocity_percent = _var(14.0)
    host.teaching_capture_provenance = {"weld_start": {"capture_source": "hbeam_scan_weld", "source": source}}
    host._active_pass_posture = active_posture
    host.node = SimpleNamespace(plan_initial_state=Mock())
    thread = Mock()
    monkeypatch.setattr(gui_module.threading, "Thread", thread)

    WeldActionGui.plan_initial_state(host)

    assert thread.call_args.kwargs["kwargs"] == expected
    assert thread.call_args.kwargs["target"] == host.node.plan_initial_state
    thread.return_value.start.assert_called_once()


def test_ctrl_c_is_an_emergency_stop_once_per_press(monkeypatch):
    host = SimpleNamespace(emergency_stop_all=Mock(), log=Mock(), _ctrl_c_keycodes={54})
    clock = iter([10.0, 10.3, 11.5])
    monkeypatch.setattr(gui_module.time, "monotonic", lambda: next(clock))
    press = lambda **kw: WeldActionGui._control_c_emergency(host, SimpleNamespace(**kw))
    assert press(state=0x4, keysym="c", keycode=54) == "break"
    assert press(state=0x4, keysym="c", keycode=54) == "break"          # auto-repeat within 1 s
    assert press(state=0x4, keysym="Hangul", keycode=54) == "break"      # Korean input: physical C key
    assert host.emergency_stop_all.call_count == 2
    assert press(state=0x0, keysym="c", keycode=54) is None              # plain c: not an emergency


def test_scan_tab_landmark_keys_save_landmarks_not_the_welding_path(tmp_path, monkeypatch):
    """Operator 2026-11-12: the Scan tab's key switch on "landmark" makes I/O/P/J/K/L calibration landmarks (wire tip
    on the groove features) in scan_teaching/landmarks_<kind>.yaml; the Welding I..L states are never written."""
    from types import SimpleNamespace
    from unittest.mock import Mock
    import numpy as np
    import yaml
    from geometry_msgs.msg import Pose
    from construct_robot.gui import precision_sensing_test_panel as panel_module
    from construct_robot.gui.precision_sensing_test_panel import LANDMARK_KEYS, PrecisionSensingTestPanel
    from construct_robot.gui.weld_action_gui import WeldActionGui
    panel = SimpleNamespace(key_target=SimpleNamespace(get=lambda: "landmark"),
                            scan_key_mode=SimpleNamespace(get=lambda: "scan_poses_3g"), capture_landmark=Mock())
    host = SimpleNamespace(precision_sensing_test_panel=panel)
    assert WeldActionGui._scan_key_mode(host) == "landmark"
    panel.key_target = SimpleNamespace(get=lambda: "scan")
    assert WeldActionGui._scan_key_mode(host) == "scan_poses_3g"

    # the panel: the measured TCP + the calibrated wire tip, latest per landmark + history
    tcp = Pose()
    tcp.position.x, tcp.position.y, tcp.position.z = 0.1, -1.8, 1.0
    tcp.orientation.w = 1.0
    node = SimpleNamespace(capture_measured_teaching_snapshot=lambda group, name: (
        ["j1"], [0.5], tcp, {"capture_source": "measured_joint_fk", "pose": name}))
    gui = SimpleNamespace(node=node, post=lambda fn, *args: fn(*args), log=Mock(), keyboard_jog_status=Mock())
    fake = SimpleNamespace(host=gui, busy=False, capturing=False, current_kind=lambda: "3G", direct_status=Mock(),
                           show_error=Mock(), landmark_path=lambda kind: tmp_path / f"landmarks_{kind.lower()}.yaml")
    monkeypatch.setattr(panel_module.tcp_calibration, "load_offset", lambda: np.array([0.0, 0.0, 0.02]))
    monkeypatch.setattr(panel_module.threading, "Thread",
                        lambda target, daemon=True: SimpleNamespace(start=target))
    PrecisionSensingTestPanel.capture_landmark(fake, "o")
    PrecisionSensingTestPanel.capture_landmark(fake, "o")
    doc = yaml.safe_load((tmp_path / "landmarks_3g.yaml").read_text())
    point = doc["points"][LANDMARK_KEYS["o"]]
    assert doc["weld_position"] == "3G" and point["key"] == "O"
    np.testing.assert_allclose(point["wire_tip_world_m"], [0.1, -1.8, 1.02])
    assert len(doc["history"]) == 2 and not fake.capturing
    fake.show_error.assert_not_called()
