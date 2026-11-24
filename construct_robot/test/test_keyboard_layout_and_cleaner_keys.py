"""Keyboard shortcuts by physical key (Korean mode / Caps Lock) and the Torch Cleaner Space / Shift keys."""

from types import SimpleNamespace
from unittest.mock import Mock

from construct_robot.gui.weld_action_gui import WeldActionGui
from construct_robot.io.x11_keycodes import _EVDEV_FALLBACK


def gui_double():
    gui = object.__new__(WeldActionGui)
    gui.root = Mock()
    gui.root.after.return_value = "after-id"
    press, release = Mock(return_value="break"), Mock()
    gui._physical_key_handlers = {"i": (press, release)}
    gui._physical_keycodes = {_EVDEV_FALLBACK["i"]: "i"}
    gui._cleaner_space_down = gui._cleaner_shift_down = False
    gui._cleaner_space_release_id = gui._cleaner_shift_release_id = None
    gui._cleaner1_output_on = False
    gui._cleaner_cut_pending_id = None
    gui.sequence_running = False
    gui._cleaner_task_selected = Mock(return_value=True)
    gui.keyboard_jog_enabled = Mock(get=Mock(return_value=False))
    gui.keyboard_velocity_arm = None
    gui.keyboard_velocity_switching = False
    gui.log, gui.error = Mock(), Mock()
    gui.post = lambda fn, *a: fn(*a)
    gui.node = Mock()
    gui.node.set_fastech_output_sync.return_value = (True, "ok")
    gui.emergency_stop_all = Mock()
    gui.torch_cleaner_panel = Mock()
    return gui, press, release


def key(keysym, keycode=_EVDEV_FALLBACK["i"]):
    return SimpleNamespace(keysym=keysym, keycode=keycode, widget=None, state=0)


def test_korean_or_uppercase_key_reaches_the_lowercase_handler():
    gui, press, release = gui_double()
    for keysym in ("I", "Hangul_YA", "0xe5d1"):
        assert gui._physical_key_press(key(keysym)) == "break"
        assert press.call_args.args[0].keysym == "i"
    gui._physical_key_release(key("Hangul_YA"))
    assert release.call_args.args[0].keysym == "i"


def test_bound_lowercase_key_is_not_handled_twice():
    gui, press, _release = gui_double()
    assert gui._physical_key_press(key("i")) is None
    press.assert_not_called()


def test_space_toggles_cleaner_1_once_per_press(monkeypatch):
    import threading
    monkeypatch.setattr(threading, "Thread", lambda target, daemon: SimpleNamespace(start=target))
    gui, _p, _r = gui_double()
    gui.cleaner_space_key(key("space"))
    gui.cleaner_space_key(key("space"))            # auto-repeat while held: ignored
    gui.node.set_fastech_output_sync.assert_called_once_with(7, True)
    gui._cleaner_space_released()
    gui.cleaner_space_key(key("space"))
    assert gui.node.set_fastech_output_sync.call_args.args == (7, False)
    assert gui._cleaner1_output_on is False


def test_shift_starts_cut_only_and_shift_again_stops():
    gui, _p, _r = gui_double()
    gui.cleaner_shift_key(key("Shift_L"))
    gui.torch_cleaner_panel.plan_or_execute_cut.assert_called_once_with(True)
    gui._cleaner_shift_released()
    gui.sequence_running = True
    gui.cleaner_shift_key(key("Shift_L"))
    gui.emergency_stop_all.assert_called_once()


def test_cleaner_keys_ignored_outside_the_cleaner_tab():
    gui, _p, _r = gui_double()
    gui._cleaner_task_selected.return_value = False
    assert gui.cleaner_space_key(key("space")) is None
    assert gui.cleaner_shift_key(key("Shift_L")) is None
    gui.node.set_fastech_output_sync.assert_not_called()
    gui.torch_cleaner_panel.plan_or_execute_cut.assert_not_called()
