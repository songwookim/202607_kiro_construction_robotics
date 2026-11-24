"""Operator 2026-11-12: an executed sequence is cleared (Delete All) when it ends; Plan-only runs keep it."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from construct_robot.gui.weld_action_gui import WeldActionGui


def host(clears, enabled=True):
    return SimpleNamespace(
        sequence_model=SimpleNamespace(finish=Mock()), sequence_status=SimpleNamespace(configure=Mock()),
        pipeline_result=Mock(), error=Mock(), log=Mock(), delete_all_sequence_steps=Mock(),
        _sequence_run_clears_on_end=clears,
        sequence_auto_delete_after_execute=SimpleNamespace(get=lambda: enabled))


@pytest.mark.parametrize("success", [True, False])
def test_an_executed_sequence_is_deleted_when_it_ends(success):
    gui = host(True)
    WeldActionGui._sequence_finished(gui, success, "done")
    gui.delete_all_sequence_steps.assert_called_once()
    assert gui._sequence_run_clears_on_end is False


@pytest.mark.parametrize("clears, enabled", [(False, True), (True, False)])
def test_plan_only_runs_or_the_switch_off_keep_the_sequence(clears, enabled):
    gui = host(clears, enabled)
    WeldActionGui._sequence_finished(gui, True, "done")
    gui.delete_all_sequence_steps.assert_not_called()
