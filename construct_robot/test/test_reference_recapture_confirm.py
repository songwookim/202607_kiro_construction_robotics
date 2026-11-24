"""A repeat I / J capture within a minute that moves the reference > 3 mm asks first (2026-11-12 cap J)."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from construct_robot.core.task_teaching_model import recapture_needs_confirmation


def test_only_a_quick_repeat_that_moves_more_than_3_mm_needs_confirmation():
    first = (100.0, (0.0062, -1.8622, 1.1709))
    # 01:16:44 -> 01:17:00: the torch had been pulled back 14.4 mm toward the robot
    delta = recapture_needs_confirmation(first, 116.0, (0.0062, -1.8478, 1.1708))
    assert delta == pytest.approx((0.0, 0.0144, -0.0001), abs=1e-6)
    assert recapture_needs_confirmation(first, 116.0, (0.0062, -1.8600, 1.1709)) is None      # 2.2 mm: a touch-up
    assert recapture_needs_confirmation(first, 161.0, (0.0062, -1.8478, 1.1708)) is None      # a new teaching later
    assert recapture_needs_confirmation(None, 116.0, (0.0, 0.0, 0.0)) is None                  # first capture


def _host(monkeypatch, answer):
    from construct_robot.gui import weld_action_gui as gui_module
    host = SimpleNamespace(log=Mock(), keyboard_jog_status=SimpleNamespace(set=Mock()))
    monkeypatch.setattr(gui_module.messagebox, "askyesno", Mock(return_value=answer))
    return gui_module, host


@pytest.mark.parametrize("answer", [True, False])
def test_gui_asks_before_overwriting_and_keeps_the_earlier_capture_on_no(monkeypatch, answer):
    gui_module, host = _host(monkeypatch, answer)
    clock = iter([100.0, 116.0, 117.0])
    monkeypatch.setattr(gui_module.time, "monotonic", lambda: next(clock))
    confirm = gui_module.WeldActionGui._confirm_reference_recapture
    assert confirm(host, "right", "j", (0.0062, -1.8622, 1.1709)) is True
    gui_module.messagebox.askyesno.assert_not_called()
    assert confirm(host, "right", "j", (0.0062, -1.8478, 1.1708)) is answer
    gui_module.messagebox.askyesno.assert_called_once()
    assert "14.4 mm" in gui_module.messagebox.askyesno.call_args.args[1]
    assert confirm(host, "right", "i", (0.0074, -1.8556, 1.0188)) is True       # I is tracked separately
    assert host._reference_captures["j"][1][1] == pytest.approx(-1.8478 if answer else -1.8622)


def _pose(x, y, z):
    return SimpleNamespace(position=SimpleNamespace(x=x, y=y, z=z),
                           orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0))


def _reference_host(confirm=True):
    names = tuple(f"right_manipulator_joint{i}" for i in range(1, 7))
    host = SimpleNamespace(
        keyboard_teaching_capture_in_progress=True, keyboard_jog_enabled=SimpleNamespace(get=lambda: True),
        keyboard_velocity_arm="right", _selected_arm=lambda: "right", sequence_running=False,
        node=SimpleNamespace(active_motion_goal=None), keyboard_jog_status=SimpleNamespace(set=Mock()),
        log=Mock(), error=Mock(), _confirm_reference_recapture=Mock(return_value=confirm), apply_linear_tcp=Mock())
    return host, (names, (0.1,) * 6, _pose(0.0063, -1.8622, 0.9973), {"capture_source": "measured_joint_fk"})


def test_i_j_are_measured_in_the_worker_and_saved_in_one_tk_step_with_the_keyboard_locked():
    """2026-11-12 03:05: the lock was released before a second, background capture; a Y-up jog started 0.2 s later
    and I was saved at the jogged pose. Now one measurement (worker) and one Tk step that saves, then unlocks."""
    from construct_robot.gui import weld_action_gui as gui_module
    host, captured = _reference_host()
    posted = []
    host.post = lambda cb, *a: posted.append((cb, a))
    host.multi_pass_registration = None
    host.node.capture_measured_teaching_snapshot = Mock(return_value=captured)
    host._finish_keyboard_reference_capture = Mock()
    gui_module.WeldActionGui._keyboard_teaching_capture_worker(host, "right", "i")
    host.node.capture_measured_teaching_snapshot.assert_called_once_with("right_manipulator", "weld_start")
    assert host.keyboard_teaching_capture_in_progress is True                 # still locked until the Tk step
    (callback, args), = posted
    assert callback is host._finish_keyboard_reference_capture
    gui_module.WeldActionGui._finish_keyboard_reference_capture(host, *args)
    host._confirm_reference_recapture.assert_called_once_with("right", "i", (0.0063, -1.8622, 0.9973))
    host.apply_linear_tcp.assert_called_once()
    assert host.apply_linear_tcp.call_args.args[0] == 0 and host.apply_linear_tcp.call_args.args[1] is captured[2]
    assert host.keyboard_teaching_capture_in_progress is False


@pytest.mark.parametrize("confirm, error", [(False, None), (True, "arm did not reach measured standstill")])
def test_a_declined_overwrite_or_a_failed_capture_saves_nothing_and_unlocks(confirm, error):
    from construct_robot.gui import weld_action_gui as gui_module
    host, captured = _reference_host(confirm)
    gui_module.WeldActionGui._finish_keyboard_reference_capture(
        host, "right", "j", "right_manipulator", None if error else captured, error)
    host.apply_linear_tcp.assert_not_called()
    assert host.keyboard_teaching_capture_in_progress is False
