"""Execute with Keyboard Teaching on: the GUI turns teaching off first and runs after a successful disable."""
from unittest.mock import Mock

from construct_robot.gui.weld_action_gui import WeldActionGui


class _Var:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


def _gui():
    gui = object.__new__(WeldActionGui)
    gui.sequence_running = False
    gui.keyboard_velocity_arm = "right"
    gui.keyboard_velocity_switching = False
    gui._after_keyboard_disabled = None
    gui.keyboard_jog_enabled = _Var(True)
    gui.keyboard_jog_enable_changed = Mock()
    gui.error = Mock()
    gui.log = Mock()
    return gui


def test_execute_disables_keyboard_and_defers_run():
    gui = _gui()
    gui.run_sequence(True, True)
    assert gui.keyboard_jog_enabled.get() is False
    gui.keyboard_jog_enable_changed.assert_called_once()
    gui.error.assert_not_called()
    assert gui._after_keyboard_disabled is not None


def test_execute_while_switching_is_refused():
    gui = _gui()
    gui.keyboard_velocity_switching = True
    gui.run_sequence(True, True)
    gui.keyboard_jog_enable_changed.assert_not_called()
    gui.error.assert_called_once()


def _result_gui(pending):
    gui = object.__new__(WeldActionGui)
    gui._after_keyboard_disabled = pending
    gui._set_keyboard_jog_enable_state = Mock()
    gui.root = Mock()
    gui.node = Mock()
    gui.precision_sensing_test_panel = Mock()
    gui.keyboard_jog_enabled = _Var(False)
    gui.keyboard_jog_status = _Var("")
    gui.multi_pass_registration = None
    gui.log = Mock()
    gui.error = Mock()
    return gui


def test_disable_success_runs_pending_execute():
    pending = Mock()
    gui = _result_gui(pending)
    gui._keyboard_velocity_mode_result("right", False, True, "ok")
    gui.root.after_idle.assert_called_once_with(pending)
    assert gui._after_keyboard_disabled is None
    assert gui.keyboard_velocity_arm is None
    gui.precision_sensing_test_panel.publish_wire_tip.assert_called_once_with()


def test_disable_failure_drops_pending_execute():
    gui = _result_gui(Mock())
    gui._keyboard_velocity_mode_result("right", False, False, "exchange failed")
    gui.root.after_idle.assert_not_called()
    assert gui._after_keyboard_disabled is None
    gui.error.assert_called_once()
