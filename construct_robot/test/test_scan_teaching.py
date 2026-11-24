"""TASK › Scan keyboard teaching: scan pose mode (O / K = local scan C / D), orientation mode (I / O / P = pass torch
orientations) and TCP calibration mode (I = sample); no robot motion."""

import math
import tkinter as tk
from types import SimpleNamespace
from unittest.mock import Mock

from geometry_msgs.msg import Pose
import pytest
import yaml

from construct_robot.gui import precision_sensing_test_panel as panel_module
from construct_robot.gui.precision_sensing_test_panel import (
    ORIENTATION_KEYS, PrecisionSensingTestPanel, SCAN_KEY_POINTS,
)
from construct_robot.gui.weld_action_gui import WeldActionGui
from test_torch_cleaner_sequence import keyboard_gui


def test_scan_key_map_holds_only_the_local_scan_poses():
    assert SCAN_KEY_POINTS == {"o": "local_start", "k": "local_end"}


def scan_gui(arm="right", enabled=True, mode="scan_poses"):
    gui = keyboard_gui(cleaner=False, arm=arm)
    gui._scan_task_selected = lambda: True
    gui.keyboard_jog_enabled = SimpleNamespace(get=lambda: enabled)
    gui.precision_sensing_test_panel = SimpleNamespace(
        capture_scan_point=Mock(), capture_orientation=Mock(), capture_tcp_sample=Mock(),
        scan_key_mode=SimpleNamespace(get=lambda: mode))
    return gui


@pytest.mark.parametrize("key,name", [("o", "local_start"), ("k", "local_end")])
def test_scan_tab_keys_save_their_point(key, name):
    gui = scan_gui()
    assert gui.keyboard_teaching_shortcut_key(SimpleNamespace(keysym=key)) == "break"
    gui.precision_sensing_test_panel.capture_scan_point.assert_called_once_with(name)
    gui.torch_cleaner_panel.capture.assert_not_called()


@pytest.mark.parametrize("gui", [scan_gui(arm=None), scan_gui(arm="left"), scan_gui(enabled=False)],
                         ids=["no-teaching", "left-arm", "teaching-disabled"])
def test_scan_keys_need_right_arm_keyboard_teaching(gui):
    assert gui.keyboard_teaching_shortcut_key(SimpleNamespace(keysym="o")) == "break"
    gui.precision_sensing_test_panel.capture_scan_point.assert_not_called()
    gui.error.assert_called_once()


def test_other_teaching_keys_are_not_saved_on_the_scan_tab():
    gui = scan_gui()
    for key in ("i", "j", "p", "l", "m", "u"):
        assert gui.keyboard_teaching_shortcut_key(SimpleNamespace(keysym=key)) == "break"
    gui.precision_sensing_test_panel.capture_scan_point.assert_not_called()
    gui.torch_cleaner_panel.capture.assert_not_called()
    assert "O=C" in gui.keyboard_jog_status.set.call_args[0][0]


def test_scan_keys_are_refused_during_motion():
    gui = scan_gui()
    gui.node.active_motion_goal = object()
    gui.keyboard_teaching_shortcut_key(SimpleNamespace(keysym="k"))
    gui.precision_sensing_test_panel.capture_scan_point.assert_not_called()
    gui.error.assert_called_once()


@pytest.mark.parametrize("key", sorted(ORIENTATION_KEYS))
def test_orientation_mode_keys_save_the_pass_orientations(key):
    gui = scan_gui(mode="orientation")
    assert gui.keyboard_teaching_shortcut_key(SimpleNamespace(keysym=key)) == "break"
    gui.precision_sensing_test_panel.capture_orientation.assert_called_once_with(ORIENTATION_KEYS[key])
    gui.precision_sensing_test_panel.capture_scan_point.assert_not_called()


def test_orientation_keys_map_i_to_passes_1_and_3():
    assert ORIENTATION_KEYS == {"i": (1, 3), "o": (2,), "p": (4,)}


def test_orientation_mode_ignores_the_other_keys():
    gui = scan_gui(mode="orientation")
    for key in ("j", "k", "l", "m", "u"):
        assert gui.keyboard_teaching_shortcut_key(SimpleNamespace(keysym=key)) == "break"
    gui.precision_sensing_test_panel.capture_orientation.assert_not_called()
    assert "I=P1+P3 orientation" in gui.keyboard_jog_status.set.call_args[0][0]


def test_tcp_calibration_mode_i_adds_a_sample():
    gui = scan_gui(mode="tcp_cal")
    assert gui.keyboard_teaching_shortcut_key(SimpleNamespace(keysym="i")) == "break"
    gui.precision_sensing_test_panel.capture_tcp_sample.assert_called_once_with()
    gui.precision_sensing_test_panel.capture_orientation.assert_not_called()


def tcp_pose():
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = 0.5, -1.0, 0.9
    pose.orientation.x, pose.orientation.w = math.sqrt(0.5), math.sqrt(0.5)
    return pose


def capture_panel(monkeypatch, tmp_path):
    interp = tk.Tcl()
    panel = object.__new__(PrecisionSensingTestPanel)
    names = [f"right_manipulator_joint{i}" for i in range(1, 7)]
    node = SimpleNamespace(
        capture_measured_teaching_snapshot=Mock(return_value=(names, [0.1] * 6, tcp_pose(), {"capture_source": "test"})))
    panel.host = SimpleNamespace(node=node, post=lambda callback, *args: callback(*args), log=Mock(), error=Mock())
    panel.busy, panel.capturing = False, False
    panel.scan_folder = tmp_path
    panel.direct_status = tk.StringVar(interp, "")
    panel.scan_poses_text = tk.StringVar(interp, "")
    panel._interp = interp
    monkeypatch.setattr(panel_module.threading, "Thread", lambda target, **kw: SimpleNamespace(start=target))
    return panel


def test_local_scan_pose_capture_saves_joints_and_tcp(monkeypatch, tmp_path):
    panel = capture_panel(monkeypatch, tmp_path)
    panel.capture_scan_point("local_start")
    panel.host.error.assert_not_called()
    document = yaml.safe_load((tmp_path / "scan_local_start.yaml").read_text())
    assert document["planning_group"] == "right_manipulator"
    assert document["joint_state"]["positions_rad"] == [0.1] * 6
    assert document["capture_provenance"]["teaching_kind"] == "sensor_scan_pose"
    assert not panel.capturing
    assert "1G: C (500.0, -1000.0, 900.0) · D 티칭 안 됨" in panel.scan_poses_text.get()


def test_capture_is_refused_while_busy_and_unknown_points_are_rejected(monkeypatch, tmp_path):
    panel = capture_panel(monkeypatch, tmp_path)
    panel.busy = True
    panel.capture_scan_point("local_end")
    panel.host.error.assert_called_once()
    panel.host.node.capture_measured_teaching_snapshot.assert_not_called()
    with pytest.raises(ValueError):
        panel.capture_scan_point("start")


def test_failed_capture_reports_and_saves_nothing(monkeypatch, tmp_path):
    panel = capture_panel(monkeypatch, tmp_path)
    panel.host.node.capture_measured_teaching_snapshot.side_effect = RuntimeError("no joint state")
    panel.capture_scan_point("local_end")
    assert "no joint state" in panel.host.error.call_args[0][0]
    assert not panel.capturing and not (tmp_path / "scan_local_end.yaml").exists()


def test_scan_tab_selection_uses_the_third_task_tab():
    gui = object.__new__(WeldActionGui)
    gui.task_notebook = SimpleNamespace(master="task", tabs=lambda: ("w", "c", "s"), select=lambda: "s")
    gui.operator_notebook = SimpleNamespace(select=lambda: "task")
    assert gui._scan_task_selected() and not gui._cleaner_task_selected()


def test_seam_tilt_matches_the_hongik_1g_rule():
    from construct_robot.core.precision_sensing_inspection import seam_tilt_deg
    assert seam_tilt_deg((0, 0, 0), (0.1, 0, 0)) == pytest.approx((0.0, 0.1))
    assert seam_tilt_deg((0, 0, 0.67), (0, 0, 0.57))[0] == pytest.approx(90.0)
    assert seam_tilt_deg((0, 0, 0), (0.1, 0, 0.1))[0] == pytest.approx(45.0)
    with pytest.raises(ValueError):
        seam_tilt_deg((1, 2, 3), (1, 2, 3))


def local_cycle_panel(monkeypatch, tmp_path):
    panel = capture_panel(monkeypatch, tmp_path)
    interp = panel._interp
    paths = {}
    for name in ("local_start", "local_end"):
        paths[name] = tmp_path / f"{name}.yaml"
        paths[name].write_text("scan teaching")
    panel.scan_point_path = lambda name: paths[name]
    monkeypatch.setattr(panel_module, "load_scan_pose", lambda path: str(path))
    monkeypatch.setattr(panel_module, "check_scan_line", Mock())
    panel.scan_speed_mm_s = tk.StringVar(interp, "30")
    panel.host.velocity_percent = tk.StringVar(interp, "30")
    panel.weld_direction = tk.StringVar(interp, "E->S")
    return panel, paths


def test_scan_four_passes_uses_the_design_layout_without_a_truth_correction(monkeypatch, tmp_path):
    panel, _paths = local_cycle_panel(monkeypatch, tmp_path)
    monkeypatch.setattr(panel_module.scan_correction, "load_correction",
                        Mock(side_effect=AssertionError("the truth correction must not be read")))
    scan, raw = panel.local_cycle_scan_config()
    assert scan["source"] == "local_1g" and scan["relative"] == "design_layout"
    assert scan["apply_correction"] is False and scan["estimator"] == "kiro"
    assert scan["tcp_speed_m_s"] == pytest.approx(0.03) and scan["velocity_scale"] == pytest.approx(0.3)
    assert "relative" not in raw and "apply_correction" not in raw     # post-weld scans remain raw recording


def test_scan_four_passes_refuses_missing_scan_poses(monkeypatch, tmp_path):
    panel, paths = local_cycle_panel(monkeypatch, tmp_path)
    paths["local_end"].unlink()
    with pytest.raises(ValueError, match="teach the local scan poses"):
        panel.local_cycle_scan_config()


@pytest.mark.parametrize("key,name", [("o", "3g_start"), ("k", "3g_end")])
def test_3g_scan_pose_mode_keys_save_the_3g_points(key, name):
    gui = scan_gui(mode="scan_poses_3g")
    assert gui.keyboard_teaching_shortcut_key(SimpleNamespace(keysym=key)) == "break"
    gui.precision_sensing_test_panel.capture_scan_point.assert_called_once_with(name)


def test_3g_scan_pose_capture_uses_its_own_file(monkeypatch, tmp_path):
    panel = capture_panel(monkeypatch, tmp_path)
    panel.capture_scan_point("3g_end")
    assert (tmp_path / "scan_3g_end.yaml").is_file() and not (tmp_path / "scan_local_end.yaml").exists()
    assert "3G: 3G C 티칭 안 됨 · 3G D (500.0, -1000.0, 900.0)" in panel.scan_poses_text.get()
