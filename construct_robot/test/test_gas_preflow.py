"""3G gas preflow before ARC ON (operator 2026-11-12 22:1x: 1 s)."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from construct_robot.application import weld_execution_controller as wec
from construct_robot.io.hicomm_welder import BIT_GAS


def controller(position, stop=False):
    host = SimpleNamespace(welding_position=position, sequence_stop_requested=stop, post=lambda fn, *a: fn(*a),
                           log=Mock())
    return wec.WeldExecutionController(host, fake_arc=lambda: False), host


def test_3g_opens_the_gas_one_second_before_arc_on(monkeypatch):
    assert wec.GAS_PREFLOW_S_3G == 1.0
    clock = iter([0.0, 0.0, 0.3, 0.6, 0.9, 1.01])
    monkeypatch.setattr(wec.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(wec.time, "sleep", lambda s: None)
    ctl, host = controller("3G")
    client = Mock()
    ctl.gas_preflow(client)
    client.set_command_bit.assert_called_once_with(BIT_GAS, True)          # left on: arc_on swaps it for ARC
    assert "GAS PREFLOW" in host.log.call_args.args[0]


def test_1g_has_no_preflow():
    ctl, _host = controller("1G")
    client = Mock()
    ctl.gas_preflow(client)
    client.set_command_bit.assert_not_called()


def test_stop_during_preflow_closes_the_gas_and_blocks_arc(monkeypatch):
    monkeypatch.setattr(wec.time, "sleep", lambda s: None)
    ctl, host = controller("3G", stop=True)
    client = Mock()
    with pytest.raises(RuntimeError, match="preflow"):
        ctl.gas_preflow(client)
    assert client.set_command_bit.call_args_list[-1].args == (BIT_GAS, False)
