"""Start touch is mandatory before ARC, bounded, and modifies only this pass's execution."""

import copy
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from construct_robot.core.cartesian_path_common import cartesian_path_length

from construct_robot.application.scan_start_touch import seek_start_touch, register_touch_height
from construct_robot.application.scan_start_touch import (START_TOUCH_SLOW_APPROACH_M_S, START_TOUCH_SLOW_ZONE_M,
                                                         approach_leg)
from construct_robot.application.scan_weld_cycle import expand_scan_weld_cycle
from construct_robot.core.sequence_model import validate_managed_weld_sequence
from test_scan_weld_cycle import cycle
from test_sequence_executor import make_host


def setup_probe(number=1):
    rows = expand_scan_weld_cycle(cycle(rescan_after_passes=False))
    steps = [row for row in rows if row.get("scan_cycle_phase") == "weld"]
    contact = next(s for s in steps if s.get("scan_cycle_pass") == number and s.get("weld_scenario_stage") == "start_contact")
    nominal = copy.deepcopy(contact["start_touch_nominal"])
    host, executor = make_host(fake_arc=True)
    node = host.node
    node.node_touch_input_states = {"right": False}
    node.fastech_touch_input_at = float("inf")          # /touch/contact samples keep arriving (change + heartbeat)
    node.touch_guard_triggered = threading.Event()
    node.touch_guard_stop_complete = threading.Event()
    node.touch_guard_stop_success = False
    node.touch_guard_edge_pose = None
    current = copy.deepcopy(nominal)
    current.position.z += .006
    node._current_tcp_pose = Mock(side_effect=lambda _group: copy.deepcopy(current))
    host._interruptible_wait = Mock(return_value=True)
    host.hicomm_client.latest_status = Mock(side_effect=lambda: dict(
        arc_ack=False, wcr_detected=False, timestamp_monotonic=time.monotonic(), feedback_current_a=0, wire_feed_m_min=0))
    node.probe_outcome = "touch"

    def move(step, execute):
        kind = step.get("path_kind")
        if execute and kind in ("start_touch_fast_world_z_descent", "start_touch_slow_world_z_descent"):
            # the runtime re-arms a fresh-edge guard for every guarded leg
            node.touch_guard_edge_pose = None
            node.touch_guard_triggered.clear()
            node.touch_guard_stop_complete.clear()
            node.touch_guard_stop_success = False
        if execute and kind == "start_touch_fast_world_z_descent" and node.probe_outcome != "missing":
            edge = copy.deepcopy(nominal)
            edge.position.z -= .0022                       # first contact (slightly overshot by the fast search)
            node.touch_guard_edge_pose = edge
            node.touch_guard_triggered.set()
            node.touch_guard_stop_complete.set()
            node.touch_guard_stop_success = True
        if execute and kind == "start_touch_slow_world_z_descent":
            if node.probe_outcome == "stop":
                host.sequence_stop_requested = True
                return False, "STOP"
            if node.probe_outcome != "missing":
                edge = copy.deepcopy(nominal)
                edge.position.z -= .002
                if node.probe_outcome == "lateral":
                    edge.position.x += .002
                node.touch_guard_edge_pose = edge
                node.touch_guard_triggered.set()
                node.touch_guard_stop_complete.set()
                node.touch_guard_stop_success = node.probe_outcome != "moving"
        return True, "planned / moved"
    node.run_sequence_cartesian_motion = Mock(side_effect=move)
    return host, executor, steps, contact


def test_plan_shows_vertical_search_without_outputs_or_registration():
    host, _executor, _steps, contact = setup_probe()
    assert seek_start_touch(host, contact, False)[0]
    host._set_fastech_output_sync.assert_not_called()
    host._interruptible_wait.assert_not_called()
    points = host.node.run_sequence_cartesian_motion.call_args.args[0]["points"]
    nominal = contact["start_touch_nominal"]
    assert points[-1].position.z == pytest.approx(nominal.position.z - .010)
    assert "start_touch_result" not in contact


@pytest.mark.parametrize("outcome,stop_short", [
    ("contact", 0.), ("early", 0.), ("side", 0.), ("missing", 0.), ("collision", 0.),
    ("contact", .0005), ("missing", .0005), ("below_limit", .0005), ("deeper", .0005), ("on_at_end", .0005),
])
def test_hbeam_entry_uses_exactly_the_checked_waypoints_before_accepting_contact(outcome, stop_short):
    host, _executor, _steps, contact = setup_probe()
    node = host.node
    goal = contact["start_touch_nominal"]
    wait, aligned, last = (copy.deepcopy(goal) for _ in range(3))
    wait.position.x -= .003
    wait.position.z += .015
    aligned.position.z += .015
    last.position.z += stop_short
    contact.update(hbeam_scan_entry=True, points=(wait, aligned, last), tcp_speed_m_s=.002)

    def move(step, execute):
        if step["path_kind"] == "hbeam_start_touch_slow_descent":
            # operator 2026-11-27: the entry ended without a contact -> the Traverse search on from its end
            assert execute and step["touch_guard"] and step["tcp_speed_m_s"] == .0005
            assert step["points"][-1].position.z == pytest.approx(last.position.z - .010)
            assert step["points"][-1].position.x == pytest.approx(last.position.x)
            if outcome == "deeper":
                edge = copy.deepcopy(last)
                edge.position.z -= .0015
                node.touch_guard_edge_pose = edge
                node.touch_guard_triggered.set()
                node.touch_guard_stop_complete.set()
                node.touch_guard_stop_success = True
            return True, "descended"
        assert step["points"] == (wait, aligned, last)
        assert step["touch_guard"] and not step["continue_after_touch"]
        if not execute:
            return (False, "collision") if outcome == "collision" else (True, "planned")
        assert step["reuse_approved_plan"]
        if outcome in ("missing", "deeper", "on_at_end"):
            if outcome == "on_at_end":         # the touch is ON when the entry stops at its end
                node.node_touch_input_states["right"] = True
                node._current_tcp_pose = lambda _group: copy.deepcopy(last)
            return True, "no contact"
        edge = copy.deepcopy(goal)
        edge.position.z += {"early": .010, "below_limit": .0002}.get(outcome, .002)
        edge.position.x += .001 if outcome == "side" else 0.
        node.touch_guard_edge_pose = edge
        node.touch_guard_triggered.set()
        node.touch_guard_stop_complete.set()
        node.touch_guard_stop_success = True
        return False, "stopped by Fastech DI0"

    node.run_sequence_cartesian_motion.side_effect = lambda step, execute: move(
        dict(step, path_kind=step.get("path_kind")), execute)
    ok, _ = seek_start_touch(host, contact, True)
    assert ok == (outcome in ("contact", "deeper", "on_at_end"))
    if outcome == "collision":
        host._set_fastech_output_sync.assert_not_called()
        assert node.run_sequence_cartesian_motion.call_count == 1
    else:
        assert [c.args for c in host._set_fastech_output_sync.call_args_list] == [(0, True), (0, False)]
    if outcome == "missing":            # entry + the 10 mm search below its end, no contact anywhere
        assert node.run_sequence_cartesian_motion.call_count == 3
    if ok:
        dz = {"deeper": stop_short - .0015, "on_at_end": stop_short}.get(outcome, .002)
        assert contact["start_touch_result"]["delta_world_m"] == pytest.approx([0., 0., dz])
    else:
        assert "start_touch_result" not in contact


def test_touch_uses_the_executed_weld_attitude_not_an_older_source_attitude():
    from construct_robot.application.scan_start_touch import configure_start_touch, START_TOUCH
    _host, _executor, steps, contact = setup_probe()
    motion = next(s for s in steps if s.get("scan_cycle_pass") == 1 and s.get("weld_scenario_stage") == "weld_motion")
    motion["points"][0].orientation.x = .1
    motion["points"][0].orientation.w = .99498743710662
    configure_start_touch([contact, motion], START_TOUCH)
    assert contact["start_touch_nominal"].orientation == motion["points"][0].orientation


@pytest.mark.parametrize("field,value", [("touch_guard", False), ("accept_initial_touch", True),
                                        ("allow_initial_touch_motion", True), ("continue_after_touch", False)])
def test_start_touch_guard_cannot_be_disabled_in_a_generated_cycle(field, value):
    _host, _executor, steps, contact = setup_probe()
    contact[field] = value
    with pytest.raises(ValueError):
        validate_managed_weld_sequence(steps, require_complete=True)


def test_fresh_touch_is_slow_vertical_and_disables_sensor_before_success():
    host, _executor, _steps, contact = setup_probe()
    assert seek_start_touch(host, contact, True)[0]
    assert [c.args for c in host._set_fastech_output_sync.call_args_list] == [(0, True), (0, False)]
    descent = host.node.run_sequence_cartesian_motion.call_args.args[0]
    assert descent["tcp_speed_m_s"] == .0005 and descent["touch_guard"]
    assert descent["accept_initial_touch"] is False
    assert descent["allow_initial_touch_motion"] is False
    assert descent["points"][0].position.x == contact["start_touch_nominal"].position.x
    assert contact["start_touch_result"]["delta_world_m"] == pytest.approx([0, 0, -.002])


@pytest.mark.parametrize("outcome", ["missing", "moving", "lateral", "stop"])
def test_no_contact_or_unsafe_stop_never_produces_registration(outcome):
    host, _executor, _steps, contact = setup_probe()
    host.node.probe_outcome = outcome
    assert seek_start_touch(host, contact, True)[0] is False
    assert "start_touch_result" not in contact
    assert host._set_fastech_output_sync.call_args.args == (0, False)
    host._execute_hicomm_weld.assert_not_called()


@pytest.mark.parametrize("state", [None, True])
def test_unknown_or_initially_high_input_cannot_skip_contact(state):
    host, _executor, _steps, contact = setup_probe()
    host.node.node_touch_input_states["right"] = state
    assert seek_start_touch(host, contact, True)[0] is False
    host.node.run_sequence_cartesian_motion.assert_not_called()
    assert host._set_fastech_output_sync.call_args.args == (0, False)


@pytest.mark.parametrize("status", [dict(arc_ack=True, wcr_detected=False),
                                  dict(arc_ack=False, wcr_detected=False, timestamp_monotonic=0)])
def test_active_or_stale_welder_feedback_blocks_touch_enable(status):
    host, _executor, _steps, contact = setup_probe()
    host.hicomm_client.latest_status.side_effect = None
    host.hicomm_client.latest_status.return_value = status
    assert seek_start_touch(host, contact, True)[0] is False
    host._set_fastech_output_sync.assert_not_called()
    host.node.run_sequence_cartesian_motion.assert_not_called()


def test_touch_off_failure_blocks_arc_even_after_a_good_contact():
    host, _executor, _steps, contact = setup_probe()
    host._set_fastech_output_sync.side_effect = [(True, "enabled"), (False, "readback mismatch")]
    ok, text = seek_start_touch(host, contact, True)
    assert not ok and "OFF failed" in text
    assert "start_touch_result" not in contact


def test_lost_input_cancels_motion_and_blocks_arc():
    host, _executor, _steps, contact = setup_probe()
    def lost_input(_step, _execute):
        host.node.node_touch_input_states["right"] = None
        assert host.node.cancel_active_motion.wait_called.wait(timeout=1)
        return True, "motion canceled"
    called = threading.Event()
    host.node.cancel_active_motion.side_effect = called.set
    host.node.cancel_active_motion.wait_called = called
    host.node.run_sequence_cartesian_motion.side_effect = lost_input
    ok, text = seek_start_touch(host, contact, True)
    assert not ok and "connection lost" in text
    assert host.node.cancel_active_motion.called
    assert host._set_fastech_output_sync.call_args.args == (0, False)
    assert "start_touch_result" not in contact


@pytest.mark.parametrize("number", [1, 4])
def test_registration_moves_this_pass_geometry_and_crater_once(number):
    host, _executor, steps, contact = setup_probe(number)
    before = copy.deepcopy(steps)
    assert seek_start_touch(host, contact, True)[0]
    register_touch_height(steps, contact)
    for old, new in zip(before, steps):
        if old.get("scan_cycle_pass") != number or old.get("weld_scenario_stage") in ("weld_wait", "start_wait", "start_safe", "start_contact"):
            for a, b in zip(old.get("points", ()), new.get("points", ())):
                assert a == b
            continue
        for key in ("usable_seam_start", "usable_seam_goal", "endpoint", "expected_start_tcp", "tcp_pose"):
            if old.get(key) is not None:
                assert new[key].position.z - old[key].position.z == pytest.approx(-.002)
                assert new[key].position.x == old[key].position.x
                assert new[key].orientation == old[key].orientation
        for a, b in zip(old.get("points", ()), new.get("points", ())):
            assert b.position.z - a.position.z == pytest.approx(-.002)
        assert new.get("waypoint_hold_s") == old.get("waypoint_hold_s")
        assert new.get("weld_weave_transverse_vector") == old.get("weld_weave_transverse_vector")
    with pytest.raises(ValueError, match="already applied"):
        register_touch_height(steps, contact)


@pytest.mark.parametrize("outcome", ["touch", "missing", "moving", "stop"])
def test_executor_registers_and_replans_before_arc_or_blocks_it(outcome, tmp_path, monkeypatch):
    from construct_robot.application.sequence_executor import record_step_conditions
    from construct_robot.io.scan_cycle_log import ScanCycleLog
    host, executor, all_steps, contact = setup_probe()
    steps = [s for s in all_steps if s.get("scan_cycle_pass") == 1]
    monkeypatch.setenv("KIRO_SCAN_CYCLE_LOG_ROOT", str(tmp_path / "cycles"))
    journal = ScanCycleLog(tmp_path / "cycles", record_step_conditions(steps, range(len(steps))), {}, True)
    host._scan_cycle_journal = journal
    host.node.probe_outcome = outcome
    motion = next(s for s in steps if s.get("weld_scenario_stage") == "weld_motion")
    original_z = motion["usable_seam_start"].position.z
    checks = []
    original_move = host.node.run_sequence_cartesian_motion.side_effect
    def move(step, execute):
        if step.get("weld_scenario_stage") == "weld_motion":
            assert step["usable_seam_start"].position.z == pytest.approx(original_z - .002)
            checks.append("execute" if execute else "preplan")
        return original_move(step, execute)
    host.node.run_sequence_cartesian_motion.side_effect = move
    def arc(kind, _settings, conditions=None):
        if kind == "on":
            assert checks == ["preplan"]
            assert conditions["weld_start_touch"]["delta_world_m"][2] == pytest.approx(-.002)
            checks.append("arc")
            host.weld_arc_on_success = True
            host.weld_arc_established_event.set()
            host.weld_arc_on_done_event.set()
        return True, "mock ARC"
    host._execute_hicomm_weld.side_effect = arc
    executor.run_groups(steps, list(range(len(steps))), True)
    if outcome == "touch":
        assert checks == ["preplan", "arc", "execute"]
        assert host._sequence_finished.call_args.args[0] is True
        summary = json.loads((journal.directory / "summary.json").read_text())
        artifact = next(a for a in summary["artifacts"] if a["kind"] == "start_touch_registration")
        assert artifact["pass_number"] == 1
        assert artifact["delta_world_m"] == pytest.approx([0, 0, -.002])
    else:
        assert checks == []
        host._execute_hicomm_weld.assert_not_called()
        assert host._sequence_finished.call_args.args[0] is False


def test_failed_registration_logging_blocks_arc(monkeypatch):
    from construct_robot.application import sequence_executor
    host, executor, all_steps, _contact = setup_probe()
    steps = [s for s in all_steps if s.get("scan_cycle_pass") == 1]
    def record(_host, _event, **data):
        if data.get("kind") == "start_touch_registration":
            host._scan_cycle_log_error = "disk write failed"
            return False
        return True
    monkeypatch.setattr(sequence_executor, "record_cycle_event", record)
    executor.run_groups(steps, list(range(len(steps))), True)
    host._execute_hicomm_weld.assert_not_called()
    assert host._sequence_finished.call_args.args[0] is False


def test_touch_goes_to_the_reference_tcp_then_searches_fast_backs_up_and_finds_the_edge_slowly():
    host, _executor, _steps, contact = setup_probe()
    calls, move = [], host.node.run_sequence_cartesian_motion.side_effect

    def record(step, execute):                       # the probe dict is updated in place between legs
        calls.append(copy.deepcopy(step))
        return move(step, execute)
    host.node.run_sequence_cartesian_motion = Mock(side_effect=record)
    assert seek_start_touch(host, contact, True)[0]
    nominal = contact["start_touch_nominal"]
    assert [c["path_kind"] for c in calls] == ["start_touch_move_to_reference_tcp", "start_touch_fast_world_z_descent",
                                                "start_touch_retract", "start_touch_slow_world_z_descent"]
    to_ref, fast, retract, slow = calls
    assert to_ref["points"][-1] == nominal and to_ref["continue_after_touch"] is False
    # the reference within the slow zone: the whole approach at the slow speed (2026-11-23: no jerk at a contact)
    assert to_ref["tcp_speed_m_s"] == (contact["start_touch_approach_speed_m_s"] or START_TOUCH_SLOW_APPROACH_M_S)
    assert fast["points"][0] == nominal and fast["tcp_speed_m_s"] == pytest.approx(.002) and fast["touch_guard"]
    assert fast["points"][-1].position.z == pytest.approx(nominal.position.z - .010)
    assert retract["touch_guard"] is False and retract["allow_initial_touch_motion"] is True
    assert retract["points"][-1].position.z == pytest.approx(nominal.position.z - .0022 + .0015)
    assert slow["points"][0] == retract["points"][-1] and slow["touch_guard"]          # from the backed-up point
    assert slow["allow_initial_touch_motion"] is False
    assert slow["points"][-1].position.z == pytest.approx(nominal.position.z - .010)
    assert slow["points"][-1].position.x == pytest.approx(nominal.position.x)
    # 2026-11-06: a TCP-speed leg with one waypoint has no length for the server ("needs a translational path")
    for leg in calls:
        if leg["tcp_speed_m_s"] > 0:
            assert len(leg["points"]) >= 2 and cartesian_path_length(leg["points"]) > 1e-4
    assert slow["tcp_speed_m_s"] == pytest.approx(.0005)
    assert contact["start_touch_result"]["delta_world_m"][2] == pytest.approx(-.002)


def test_an_unconfirmed_contact_before_the_reference_tcp_blocks_the_pass():
    host, _executor, _steps, contact = setup_probe()
    nominal = contact["start_touch_nominal"]
    node = host.node
    kinds = []

    def move(step, execute):
        kinds.append(step["path_kind"])
        if execute and step["path_kind"] == "start_touch_move_to_reference_tcp":
            edge = copy.deepcopy(nominal)
            edge.position.z += .001                                            # surface above START
            node.touch_guard_edge_pose = edge
            node.touch_guard_triggered.set()
            return False, "touch guard stop"
        return True, "moved"
    node.run_sequence_cartesian_motion = Mock(side_effect=move)
    ok, message = seek_start_touch(host, contact, True)
    assert not ok and "without a confirmed stop pose" in message
    assert "start_touch_slow_world_z_descent" not in kinds and "start_touch_result" not in contact
    host._set_fastech_output_sync.assert_called_with(0, False)                 # sensor off afterwards


def test_plan_preview_goes_to_the_reference_tcp_then_down():
    host, _executor, _steps, contact = setup_probe()
    assert seek_start_touch(host, contact, False)[0]
    points = host.node.run_sequence_cartesian_motion.call_args.args[0]["points"]
    assert points[0] == contact["start_touch_nominal"] and len(points) == 2


def _arrival(host, contact, outcome):
    node = host.node
    nominal = copy.deepcopy(contact["start_touch_nominal"])
    original = node.run_sequence_cartesian_motion.side_effect

    def move(step, execute):
        if execute and step.get("path_kind") == "start_touch_move_to_reference_tcp":
            if outcome == "on_arrival":
                node.node_touch_input_states["right"] = True
                node._current_tcp_pose = Mock(return_value=copy.deepcopy(nominal))
            elif outcome == "early":
                edge = copy.deepcopy(nominal)
                edge.position.z += .003
                node.touch_guard_edge_pose = edge
                node.touch_guard_triggered.set()
                node.touch_guard_stop_complete.set()
                node.touch_guard_stop_success = True
            return True, "moved"
        return original(step, execute)
    node.run_sequence_cartesian_motion = Mock(side_effect=move)


def test_touch_already_on_at_the_reference_tcp_skips_the_descent():
    host, _executor, _steps, contact = setup_probe()
    _arrival(host, contact, "on_arrival")
    assert seek_start_touch(host, contact, True)[0]
    kinds = [c.args[0]["path_kind"] for c in host.node.run_sequence_cartesian_motion.call_args_list]
    assert kinds == ["start_touch_move_to_reference_tcp"]
    assert contact["start_touch_result"]["delta_world_m"] == pytest.approx([0, 0, 0])
    assert host._set_fastech_output_sync.call_args.args == (0, False)


def test_a_contact_just_before_the_taught_start_goes_on_to_the_start_and_welds_from_it():
    """Operator 2026-11-12: the weld goes to the taught position; a contact on the way (within 2 mm) is passed and the
    pass is not moved off the plate (it used to weld from the contact: +1.0 / +1.1 mm at 00:07 / 00:10)."""
    host, _executor, _steps, contact = setup_probe()
    nominal = copy.deepcopy(contact["start_touch_nominal"])
    node = host.node
    legs = []

    def move(step, execute):
        legs.append((step["path_kind"], step.get("touch_guard"), [copy.deepcopy(p) for p in step["points"]]))
        if execute and step["path_kind"] == "start_touch_move_to_reference_tcp":
            edge = copy.deepcopy(nominal)
            edge.position.z += .0011                                          # 1.1 mm before START
            node.touch_guard_edge_pose = edge
            node.touch_guard_triggered.set()
            node.touch_guard_stop_complete.set()
            node.touch_guard_stop_success = True
            node._current_tcp_pose = Mock(return_value=copy.deepcopy(edge))
        if execute and step["path_kind"] == "start_touch_continue_to_taught_start":
            node.node_touch_input_states["right"] = True                       # pressed at START, as taught
            node._current_tcp_pose = Mock(return_value=copy.deepcopy(nominal))
        return True, "moved"
    node.run_sequence_cartesian_motion = Mock(side_effect=move)
    ok, message = seek_start_touch(host, contact, True)
    assert ok, message
    assert [kind for kind, _g, _p in legs] == ["start_touch_move_to_reference_tcp",
                                                "start_touch_continue_to_taught_start"]
    _kind, guarded, points = legs[1]
    assert guarded is False and points[-1] == nominal                          # on to the taught START
    assert contact["start_touch_result"]["delta_world_m"] == pytest.approx([0, 0, 0])
    assert host._set_fastech_output_sync.call_args.args == (0, False)


def test_a_contact_farther_before_the_taught_start_still_goes_on_to_the_start():
    """Operator 2026-11-12 03:56: no distance limit (2 mm blocked a contact 2.21 mm before START) - always on to the
    taught START; the distance is reported."""
    host, _executor, _steps, contact = setup_probe()
    _arrival(host, contact, "early")                                           # 3 mm before START
    node = host.node
    move = node.run_sequence_cartesian_motion.side_effect

    kinds = []

    def on_to_start(step, execute):
        kinds.append(step["path_kind"])
        if execute and step["path_kind"] == "start_touch_continue_to_taught_start":
            node.node_touch_input_states["right"] = True
            node._current_tcp_pose = Mock(return_value=copy.deepcopy(contact["start_touch_nominal"]))
            return True, "moved"
        return move(step, execute)
    node.run_sequence_cartesian_motion = Mock(side_effect=on_to_start)
    ok, message = seek_start_touch(host, contact, True)
    assert ok, message
    assert "3.00 mm before the taught START" in message
    assert kinds == ["start_touch_move_to_reference_tcp", "start_touch_continue_to_taught_start"]
    assert contact["start_touch_result"]["delta_world_m"] == pytest.approx([0, 0, 0])
    assert contact["start_touch_result"]["contact_before_taught_start_m"] == pytest.approx(.003)


def test_released_at_the_taught_start_searches_on_from_there():
    host, _executor, _steps, contact = setup_probe()
    nominal = copy.deepcopy(contact["start_touch_nominal"])
    node = host.node
    original = node.run_sequence_cartesian_motion.side_effect

    def move(step, execute):
        if execute and step["path_kind"] == "start_touch_move_to_reference_tcp":
            edge = copy.deepcopy(nominal)
            edge.position.z += .0005
            node.touch_guard_edge_pose = edge
            node.touch_guard_triggered.set()
            node.touch_guard_stop_complete.set()
            node.touch_guard_stop_success = True
            return True, "moved"
        if execute and step["path_kind"] == "start_touch_continue_to_taught_start":
            node.touch_guard_triggered.clear()
            return True, "moved"                                               # touch released (input stays LOW)
        return original(step, execute)
    node.run_sequence_cartesian_motion = Mock(side_effect=move)
    ok, message = seek_start_touch(host, contact, True)
    assert ok, message
    assert contact["start_touch_result"]["delta_world_m"] == pytest.approx([0, 0, -.002])   # deeper only


def test_an_early_contact_off_the_vertical_or_far_above_the_start_still_ends_at_the_taught_start():
    """Operator 2026-11-12 03:56 (no limit): a contact sideways or 7 mm before START also goes on to START; the pass
    then welds from START or deeper, never from the contact."""
    for shift in ((.002, 0, 0), (0, 0, .004)):                      # sideways / above the approach start (+6 mm)
        host, _executor, _steps, contact = setup_probe()
        _arrival(host, contact, "early")
        move = host.node.run_sequence_cartesian_motion.side_effect

        def shifted(step, execute, move=move, shift=shift, node=host.node):
            out = move(step, execute)
            if step["path_kind"] == "start_touch_move_to_reference_tcp" and node.touch_guard_edge_pose is not None:
                for axis, d in zip("xyz", shift):
                    setattr(node.touch_guard_edge_pose.position, axis, getattr(node.touch_guard_edge_pose.position, axis) + d)
            return out
        host.node.run_sequence_cartesian_motion = Mock(side_effect=shifted)
        ok, message = seek_start_touch(host, contact, True)
        assert ok, message
        assert "before the taught START" in message
        assert contact["start_touch_result"]["delta_world_m"][2] <= 0.0                # never off the plate

def test_centre_probe_moves_sideways_and_starts_above_the_bottom():
    from construct_robot.application.scan_start_touch import configure_start_touch
    _host, _executor, steps, contact = setup_probe()
    motion = next(s for s in steps if s.get("scan_cycle_pass") == 1 and s.get("weld_scenario_stage") == "weld_motion")
    start = motion["usable_seam_start"]
    configure_start_touch([contact, motion], dict(speed_m_s=0.0005, max_descent_m=0.010,
                                                  lateral_offset_m=[0.002, -0.001, 0.0], approach_clearance_m=0.005))
    nominal = contact["start_touch_nominal"]
    assert (nominal.position.x, nominal.position.y, nominal.position.z) == pytest.approx(
        (start.position.x + 0.002, start.position.y - 0.001, start.position.z))
    reference, bottom = contact["points"]
    assert reference.position.z == pytest.approx(nominal.position.z + 0.005)
    assert bottom.position.z == pytest.approx(nominal.position.z - 0.010)


def test_centre_probe_accepts_a_touch_above_the_expected_bottom():
    """A longer wire touches before the expected bottom: inside the clearance it is a valid height (dz > 0)."""
    host, _executor, _steps, contact = setup_probe()
    contact["start_touch_probe"] = dict(contact["start_touch_probe"], approach_clearance_m=0.005)
    node = host.node
    nominal = copy.deepcopy(contact["start_touch_nominal"])
    first_points = []

    def move(step, execute):
        first_points.append(copy.deepcopy(step["points"]))
        if execute and step.get("path_kind") in ("start_touch_fast_world_z_descent",
                                                 "start_touch_slow_world_z_descent"):
            edge = copy.deepcopy(nominal)
            edge.position.z += .003
            node.touch_guard_edge_pose = edge
            node.touch_guard_triggered.set()
            node.touch_guard_stop_complete.set()
            node.touch_guard_stop_success = True
        return True, "moved"
    node.run_sequence_cartesian_motion = Mock(side_effect=move)
    assert seek_start_touch(host, contact, True)[0]
    reference = first_points[0][-1]                  # the slow approach leg: (measured TCP, reference)
    assert reference.position.z == pytest.approx(nominal.position.z + 0.005)
    assert contact["start_touch_result"]["delta_world_m"] == pytest.approx([0, 0, 0.003])


@pytest.mark.parametrize("position, number, outcome", [
    ("1G", 1, "touch"), ("3G", 2, "touch"), ("1G", 3, "missing"), ("3G", 3, "early"),
])
@pytest.mark.parametrize("via_opening", [False, True])
def test_flat_plate_traverse_searches_once_on_the_selected_start_normal(position, number, outcome, via_opening):
    from construct_robot.application.scan_start_touch import configure_start_touch, start_touch_policy

    host, _, steps, contact = setup_probe(number)
    node = host.node
    normal = np.array([.1, 0., np.sqrt(.99)] if position == "1G" else [.2, np.sqrt(.96), 0.])

    def xyz(pose):
        return np.array([pose.position.x, pose.position.y, pose.position.z])

    def offset(pose, shift):
        target = copy.deepcopy(pose)
        target.position.x, target.position.y, target.position.z = xyz(pose) + shift
        return target

    motion = next(s for s in steps if s.get("scan_cycle_pass") == number and s.get("weld_scenario_stage") == "weld_motion")
    target = motion["points"][0]
    motion["usable_seam_start"] = offset(target, [.002, .001, 0.])
    configure_start_touch([contact, motion], start_touch_policy(position, plate_normal_world=normal))
    nominal = contact["start_touch_nominal"]
    assert nominal == target
    current = offset(target, .015 * normal)
    if via_opening:
        lip = offset(target, [.003, .002, .006])
        contact["start_touch_via"] = (lip,)
    node._current_tcp_pose = Mock(side_effect=lambda _: copy.deepcopy(current))
    motions = []
    height = .0012 if position == "1G" else -.0012

    def move(step, execute):
        nonlocal current
        assert execute and step["collision_checking"] and step["touch_guard"]
        motions.append(copy.deepcopy(step))
        current = copy.deepcopy(step["points"][-1])
        searching = step["path_kind"] == "start_touch_plate_normal_descent"
        if outcome == "early" or (searching and outcome == "touch"):
            current = offset(nominal, normal * height) if searching else current
            node.touch_guard_edge_pose = current
            node.touch_guard_triggered.set()
            node.touch_guard_stop_complete.set()
            node.touch_guard_stop_success = True
            return step["continue_after_touch"], "contact"
        return True, "moved"

    node.run_sequence_cartesian_motion = Mock(side_effect=move)
    ok, message = seek_start_touch(host, contact, True)
    assert [call.args for call in host._set_fastech_output_sync.call_args_list] == [(0, True), (0, False)]
    if via_opening:
        assert motions[0]["points"][1] == lip and not motions[0]["continue_after_touch"]
    searches = [step for step in motions if step["path_kind"] != "start_touch_move_to_reference_tcp"]
    if outcome == "early":
        assert searches == []
    else:
        search, = searches
        assert search["path_kind"] == "start_touch_plate_normal_descent"
        assert search["tcp_speed_m_s"] == .0005
        np.testing.assert_allclose(xyz(search["points"][0]) - xyz(target), .005 * normal, atol=1e-12)
        np.testing.assert_allclose(xyz(search["points"][-1]) - xyz(target), -.010 * normal, atol=1e-12)
    if outcome != "touch":
        assert not ok and "ARC 차단" in message
        assert "start_touch_result" not in contact
    else:
        assert ok, message
        original_goal = xyz(motion["points"][-1])
        assert contact["start_touch_result"]["delta_world_m"] == pytest.approx(height * normal)
        register_touch_height(steps, contact)
        np.testing.assert_allclose(xyz(motion["points"][-1]) - original_goal, height * normal, atol=1e-12)


def test_flat_plate_traverse_uses_the_seam_start_before_an_existing_lead_in():
    from construct_robot.application.scan_start_touch import configure_start_touch, start_touch_policy

    _, _, steps, contact = setup_probe()
    motion = next(s for s in steps if s.get("scan_cycle_pass") == 1 and s.get("weld_scenario_stage") == "weld_motion")
    lead_start = copy.deepcopy(motion["points"][0])
    lead_start.position.x -= .008
    motion["points"] = (lead_start, *motion["points"])
    configure_start_touch([contact, {"role": "lead_in"}, motion], start_touch_policy("1G", plate_normal_world=[0, 0, 1]))
    assert contact["start_touch_nominal"] == motion["usable_seam_start"]


@pytest.mark.parametrize("policy", [dict(approach_clearance_m=0.006), dict(lateral_offset_m=[0.007, 0.0, 0.0]),
                                    dict(lateral_offset_m=[0.0, 0.0, 0.001])])
def test_centre_probe_policy_is_bounded(policy):
    host, _executor, _steps, contact = setup_probe()
    contact["start_touch_probe"] = dict(contact["start_touch_probe"], **policy)
    ok, message = seek_start_touch(host, contact, True)
    assert not ok and "invalid" in message
    host.node.run_sequence_cartesian_motion.assert_not_called()


def test_3g_touch_searches_into_the_standing_plate_and_moves_the_pass_along_its_normal():
    """search_up_world = the plate normal (+Y toward the robot): the search runs along -Y, height checks along Y,
    and the registration moves the pass along Y only."""
    from construct_robot.application.scan_start_touch import START_TOUCH, configure_start_touch
    host, _executor, steps, contact = setup_probe()
    motion = next(s for s in steps if s.get("scan_cycle_pass") == 1 and s.get("weld_scenario_stage") == "weld_motion")
    configure_start_touch([contact, motion], dict(START_TOUCH, search_up_world=(0.0, 1.0, 0.0)))
    nominal = copy.deepcopy(contact["start_touch_nominal"])
    node = host.node
    current = copy.deepcopy(nominal)
    current.position.y += .006
    node._current_tcp_pose = Mock(side_effect=lambda _group: copy.deepcopy(current))
    legs = []

    def move(step, execute):
        kind = step.get("path_kind")
        legs.append((kind, [copy.deepcopy(p) for p in step["points"]]))
        if execute and kind in ("start_touch_fast_world_z_descent", "start_touch_slow_world_z_descent"):
            edge = copy.deepcopy(nominal)
            edge.position.y -= .0022 if "fast" in kind else .002
            node.touch_guard_edge_pose = edge
            node.touch_guard_triggered.set()
            node.touch_guard_stop_complete.set()
            node.touch_guard_stop_success = True
        return True, "moved"
    node.run_sequence_cartesian_motion = Mock(side_effect=move)
    ok, message = seek_start_touch(host, contact, True)
    assert ok and "World Y -2.000 mm" in message
    bottom = dict(legs)["start_touch_fast_world_z_descent"][-1]
    assert bottom.position.y == pytest.approx(nominal.position.y - .010)
    assert bottom.position.z == pytest.approx(nominal.position.z)
    back = dict(legs)["start_touch_retract"][-1]
    assert back.position.y == pytest.approx(nominal.position.y - .0022 + .0015)
    assert contact["start_touch_result"]["delta_world_m"] == pytest.approx([0, -.002, 0])
    goal = copy.deepcopy(motion["points"][-1])
    register_touch_height(steps, contact)
    assert motion["points"][-1].position.y == pytest.approx(goal.position.y - .002)
    assert motion["points"][-1].position.z == pytest.approx(goal.position.z)


def test_a_contact_just_below_the_taught_start_still_retracts_the_full_distance():
    """2026-11-08 14:11 / 14:14: a contact 0.3 mm below the taught start (shorter wire after a weld) capped the retract
    at the start height - 0.3 mm, a motionless MoveIt path, touch still ON. The retract is always the full 1.5 mm."""
    from construct_robot.application.scan_start_touch import START_TOUCH, configure_start_touch
    host, _executor, steps, contact = setup_probe()
    motion = next(s for s in steps if s.get("scan_cycle_pass") == 1 and s.get("weld_scenario_stage") == "weld_motion")
    configure_start_touch([contact, motion], dict(START_TOUCH, search_up_world=(0.0, 1.0, 0.0)))
    nominal = copy.deepcopy(contact["start_touch_nominal"])
    node = host.node
    current = copy.deepcopy(nominal)
    current.position.y += .006
    node._current_tcp_pose = Mock(side_effect=lambda _group: copy.deepcopy(current))
    legs = []

    def move(step, execute):
        kind = step.get("path_kind")
        legs.append((kind, [copy.deepcopy(p) for p in step["points"]]))
        if execute and kind in ("start_touch_fast_world_z_descent", "start_touch_slow_world_z_descent"):
            edge = copy.deepcopy(nominal)
            edge.position.y -= .0003 if "fast" in kind else .00025
            node.touch_guard_edge_pose = edge
            node.touch_guard_triggered.set()
            node.touch_guard_stop_complete.set()
            node.touch_guard_stop_success = True
        return True, "moved"
    node.run_sequence_cartesian_motion = Mock(side_effect=move)
    ok, message = seek_start_touch(host, contact, True)
    assert ok, message
    back = dict(legs)["start_touch_retract"][-1]
    assert back.position.y == pytest.approx(nominal.position.y - .0003 + .0015)      # 1.2 mm above the taught start


def test_3g_searches_once_slowly_from_the_weld_start_until_the_touch():
    """Operator 2026-11-08: 3G simply goes to the weld start, then on along -Y at the slow speed until the touch and
    welds from there - no fast stage, no retract."""
    from construct_robot.application.scan_start_touch import START_TOUCH_3G, configure_start_touch
    host, _executor, steps, contact = setup_probe()
    motion = next(s for s in steps if s.get("scan_cycle_pass") == 1 and s.get("weld_scenario_stage") == "weld_motion")
    configure_start_touch([contact, motion], START_TOUCH_3G)
    nominal = copy.deepcopy(contact["start_touch_nominal"])
    node = host.node
    current = copy.deepcopy(nominal)
    current.position.y += .006
    node._current_tcp_pose = Mock(side_effect=lambda _group: copy.deepcopy(current))
    legs = []

    def move(step, execute):
        kind = step.get("path_kind")
        legs.append((kind, [copy.deepcopy(p) for p in step["points"]]))
        if execute and kind in ("start_touch_fast_world_z_descent", "start_touch_slow_world_z_descent"):
            edge = copy.deepcopy(nominal)
            edge.position.y -= .0003 if "fast" in kind else .00025
            node.touch_guard_edge_pose = edge
            node.touch_guard_triggered.set()
            node.touch_guard_stop_complete.set()
            node.touch_guard_stop_success = True
        return True, "moved"
    node.run_sequence_cartesian_motion = Mock(side_effect=move)
    ok, message = seek_start_touch(host, contact, True)
    assert ok, message
    kinds = [kind for kind, _points in legs]
    assert kinds == ["start_touch_move_to_reference_tcp", "start_touch_slow_world_z_descent"], kinds
    slow = dict(legs)["start_touch_slow_world_z_descent"]
    assert slow[0].position.y == pytest.approx(nominal.position.y)                    # from the weld start
    assert contact["start_touch_result"]["delta_world_m"] == pytest.approx([0, -.00025, 0])


def test_3g_build_searches_world_minus_y():
    """Operator 2026-11-08: the 3G traverse searches World -Y (toward the plate, away from the robot) as 1G searches
    World -Z; the 1G policy stays World Z."""
    from construct_robot.application.scan_start_touch import START_TOUCH, START_TOUCH_3G, search_up
    assert search_up(START_TOUCH_3G) == [0.0, 1.0, 0.0]
    assert search_up(START_TOUCH) == [0.0, 0.0, 1.0]
    assert {k: v for k, v in START_TOUCH_3G.items() if k not in ("search_up_world", "two_stage", "approach_contact_max_across_m", "on_line_max_across_m",
                                                     "check_across")} == START_TOUCH
    assert START_TOUCH_3G["two_stage"] is False and START_TOUCH.get("two_stage", True)          # 3G: one slow search


@pytest.mark.parametrize("before_m, welds", [(.0012, True), (.0032, True)])
def test_3g_contact_on_the_diagonal_approach_goes_on_to_the_taught_start(before_m, welds):
    """Operator 2026-11-12 (replaces 11-08 21:07 'weld from the contact'): the move goes on to the taught START and
    welds from it, whatever the contact distance (03:56: no limit). Never moved toward the robot."""
    from construct_robot.application.scan_start_touch import START_TOUCH_3G, configure_start_touch
    host, _executor, steps, contact = setup_probe()
    motion = next(s for s in steps if s.get("scan_cycle_pass") == 1 and s.get("weld_scenario_stage") == "weld_motion")
    configure_start_touch([contact, motion], START_TOUCH_3G)
    nominal = copy.deepcopy(contact["start_touch_nominal"])
    node = host.node
    current = copy.deepcopy(nominal)
    current.position.y += .007
    current.position.x -= .003
    node._current_tcp_pose = Mock(side_effect=lambda _group: copy.deepcopy(current))
    kinds = []

    def move(step, execute):
        kinds.append(step.get("path_kind"))
        if execute and step.get("path_kind") == "start_touch_move_to_reference_tcp":
            edge = copy.deepcopy(nominal)
            edge.position.x -= before_m * .6
            edge.position.y += before_m * .8
            node.touch_guard_edge_pose = edge
            node.touch_guard_triggered.set()
            node.touch_guard_stop_complete.set()
            node.touch_guard_stop_success = True
        if execute and step.get("path_kind") == "start_touch_continue_to_taught_start":
            node.node_touch_input_states["right"] = True
            node._current_tcp_pose = Mock(return_value=copy.deepcopy(nominal))
        return True, "moved"
    node.run_sequence_cartesian_motion = Mock(side_effect=move)
    success, message = seek_start_touch(host, contact, True)
    if welds:
        assert success, message
        assert kinds == ["start_touch_move_to_reference_tcp", "start_touch_continue_to_taught_start"]
        assert contact["start_touch_result"]["delta_world_m"] == pytest.approx([0, 0, 0])
    else:
        assert not success and "before the taught START" in message
        assert kinds == ["start_touch_move_to_reference_tcp"]
    assert host._set_fastech_output_sync.call_args.args == (0, False)


def test_1g_contact_off_the_vertical_approach_still_blocks():
    """The 1G policy has no approach allowance: an early contact 2 mm sideways keeps blocking ARC."""
    from construct_robot.application.scan_start_touch import START_TOUCH
    assert START_TOUCH.get("approach_contact_max_across_m", 0.0) == 0.0


@pytest.mark.parametrize("along_seam_m", [.00055, .0012, .004])
def test_3g_search_touch_off_the_line_still_welds_from_the_height(along_seam_m):
    """Operator 2026-11-09 00:12: the -Y search touched 0.37 mm above START with the TCP 0.55 mm along World Z (the
    standing seam) and 0.1 mm in X; 3G allows 1 mm across the search line and keeps the -Y-only registration
    (2026-11-12: clamped at the taught START - the pass never moves toward the robot)."""
    from construct_robot.application.scan_start_touch import START_TOUCH_3G, configure_start_touch
    host, _executor, steps, contact = setup_probe()
    motion = next(s for s in steps if s.get("scan_cycle_pass") == 1 and s.get("weld_scenario_stage") == "weld_motion")
    configure_start_touch([contact, motion], START_TOUCH_3G)
    nominal = copy.deepcopy(contact["start_touch_nominal"])
    node = host.node
    current = copy.deepcopy(nominal)
    current.position.y += .007
    node._current_tcp_pose = Mock(side_effect=lambda _group: copy.deepcopy(current))

    def move(step, execute):
        if execute and step.get("path_kind") == "start_touch_slow_world_z_descent":
            edge = copy.deepcopy(nominal)
            edge.position.x += .0001
            edge.position.y += .00037
            edge.position.z += along_seam_m
            node.touch_guard_edge_pose = edge
            node.touch_guard_triggered.set()
            node.touch_guard_stop_complete.set()
            node.touch_guard_stop_success = True
        return True, "moved"
    node.run_sequence_cartesian_motion = Mock(side_effect=move)
    success, message = seek_start_touch(host, contact, True)
    assert success, message
    # operator 2026-11-12: never off the plate - a touch reported above the taught START welds from START
    assert contact["start_touch_result"]["delta_world_m"] == pytest.approx([0, 0, 0])


def test_the_on_line_tolerance_is_bounded():
    from construct_robot.application.scan_start_touch import START_TOUCH, START_TOUCH_3G
    host, _executor, _steps, contact = setup_probe()
    contact["start_touch_probe"] = dict(START_TOUCH_3G, on_line_max_across_m=.002)
    ok, message = seek_start_touch(host, contact, True)
    assert not ok and "invalid bounded start-touch policy" in message
    assert START_TOUCH.get("on_line_max_across_m") is None                      # 1G keeps 0.5 mm


def test_3g_touch_height_window_still_blocks():
    """No sideways limit in 3G, but a touch above the approach start or below the bounded search still blocks ARC."""
    from construct_robot.application.scan_start_touch import START_TOUCH_3G, configure_start_touch
    host, _executor, steps, contact = setup_probe()
    motion = next(s for s in steps if s.get("scan_cycle_pass") == 1 and s.get("weld_scenario_stage") == "weld_motion")
    configure_start_touch([contact, motion], START_TOUCH_3G)
    nominal = copy.deepcopy(contact["start_touch_nominal"])
    node = host.node
    node._current_tcp_pose = Mock(side_effect=lambda _group: copy.deepcopy(nominal))

    def move(step, execute):
        if execute and step.get("path_kind") == "start_touch_slow_world_z_descent":
            edge = copy.deepcopy(nominal)
            edge.position.y -= .012                                            # below the 10 mm search
            node.touch_guard_edge_pose = edge
            node.touch_guard_triggered.set()
            node.touch_guard_stop_complete.set()
            node.touch_guard_stop_success = True
        return True, "moved"
    node.run_sequence_cartesian_motion = Mock(side_effect=move)
    ok, message = seek_start_touch(host, contact, True)
    assert not ok and "start_touch_result" not in contact


def test_arrival_waits_for_a_touch_sample_after_arrival_and_never_searches_into_a_late_contact():
    """2026-11-12 02:30: the contact (1 mm before START) reached the GUI 1.2 s late; at arrival the input still read
    OFF and the 10 mm search was sent into the plate. The arrival decision now uses a sample received after arrival."""
    host, _executor, _steps, contact = setup_probe()
    node = host.node
    node.fastech_touch_input_at = 0.0                   # last sample long before arrival
    original = node.run_sequence_cartesian_motion.side_effect
    kinds = []

    def late_sample():
        time.sleep(.1)
        node.node_touch_input_states["right"] = True
        node.fastech_touch_input_at = time.monotonic()

    def move(step, execute):
        kinds.append(step["path_kind"])
        if execute and step["path_kind"] == "start_touch_move_to_reference_tcp":
            threading.Thread(target=late_sample, daemon=True).start()
            node._current_tcp_pose = Mock(return_value=copy.deepcopy(contact["start_touch_nominal"]))
            return True, "moved"
        return original(step, execute)
    node.run_sequence_cartesian_motion = Mock(side_effect=move)
    ok, message = seek_start_touch(host, contact, True)
    assert ok, message
    assert kinds == ["start_touch_move_to_reference_tcp"]                       # no search
    assert contact["start_touch_result"]["delta_world_m"] == pytest.approx([0, 0, 0])


def test_no_touch_sample_after_arrival_blocks_arc(monkeypatch):
    from construct_robot.application import scan_start_touch
    monkeypatch.setattr(scan_start_touch, "TOUCH_FRESH_SAMPLE_TIMEOUT_S", .1)
    host, _executor, _steps, contact = setup_probe()
    host.node.fastech_touch_input_at = 0.0
    monkeypatch.setattr(scan_start_touch.fresh_touch_state, "__defaults__", (.1,))
    ok, message = seek_start_touch(host, contact, True)
    assert not ok and "no fresh touch input sample" in message and "start_touch_result" not in contact
    kinds = [c.args[0]["path_kind"] for c in host.node.run_sequence_cartesian_motion.call_args_list]
    assert kinds == ["start_touch_move_to_reference_tcp"]
    assert host._set_fastech_output_sync.call_args.args == (0, False)


def test_start_touch_policy_scan_estimated_3g_start_probes_from_above():
    """Operator 2026-11-12 18:4x: a 3G START from a scan estimate (capture_source scan_estimate) searches from
    CENTRE_PROBE_CLEARANCE_M above it; a taught 3G START and 1G keep their policies."""
    from construct_robot.application.scan_start_touch import (
        CENTRE_PROBE_CLEARANCE_M, START_TOUCH, START_TOUCH_3G, start_touch_policy)
    scan = start_touch_policy("3G", {"capture_source": "scan_estimate", "joint_state": "IK seed"})
    assert scan == dict(START_TOUCH_3G, approach_clearance_m=CENTRE_PROBE_CLEARANCE_M)
    assert start_touch_policy("3G", None) == START_TOUCH_3G
    assert start_touch_policy("3G", {"capture_source": "measured_joint_fk"}) == START_TOUCH_3G
    assert start_touch_policy("1G", {"capture_source": "scan_estimate"}) == START_TOUCH
    scan["search_up_world"].append(9)                     # a copy: the module policies stay unchanged
    assert START_TOUCH_3G["search_up_world"] == [0.0, 1.0, 0.0]


@pytest.mark.parametrize("floor_m", [.00208, -.0007])
def test_3g_scan_start_welds_at_the_touched_floor_above_or_below(floor_m):
    """Scan-estimated 3G START (18:2x: the floor 2.08 mm above it): the search runs -Y from 5 mm above START and the
    touch - above or below START - is the weld start height; the whole pass moves along Y only."""
    from construct_robot.application.scan_start_touch import configure_start_touch, start_touch_policy
    host, _executor, steps, contact = setup_probe()
    motion = next(s for s in steps if s.get("scan_cycle_pass") == 1 and s.get("weld_scenario_stage") == "weld_motion")
    configure_start_touch([contact, motion], start_touch_policy("3G", {"capture_source": "scan_estimate"}))
    nominal = copy.deepcopy(contact["start_touch_nominal"])
    node = host.node
    current = copy.deepcopy(nominal)
    current.position.y += .005                            # the start wait (5 mm above START)
    node._current_tcp_pose = Mock(side_effect=lambda _group: copy.deepcopy(current))
    legs = []

    def move(step, execute):
        kind = step.get("path_kind")
        legs.append((kind, [copy.deepcopy(p) for p in step["points"]]))
        if execute and kind == "start_touch_slow_world_z_descent":
            edge = copy.deepcopy(nominal)
            edge.position.y += floor_m
            node.touch_guard_edge_pose = edge
            node.touch_guard_triggered.set()
            node.touch_guard_stop_complete.set()
            node.touch_guard_stop_success = True
        return True, "moved"
    node.run_sequence_cartesian_motion = Mock(side_effect=move)
    ok, message = seek_start_touch(host, contact, True)
    assert ok, message
    assert [kind for kind, _p in legs] == ["start_touch_move_to_reference_tcp", "start_touch_slow_world_z_descent"]
    slow = dict(legs)["start_touch_slow_world_z_descent"]
    assert slow[0].position.y == pytest.approx(nominal.position.y + .005)          # from 5 mm above START
    assert slow[-1].position.y == pytest.approx(nominal.position.y - .010)
    assert contact["start_touch_result"]["delta_world_m"] == pytest.approx([0, floor_m, 0])
    assert "contact_before_taught_start_m" not in contact["start_touch_result"]
    goal = copy.deepcopy(motion["points"][-1])
    register_touch_height(steps, contact)
    assert motion["points"][-1].position.y == pytest.approx(goal.position.y + floor_m)
    assert motion["points"][-1].position.x == pytest.approx(goal.position.x)


def test_a_long_approach_is_fast_to_8_mm_before_the_reference_then_slow():
    """2026-11-23: a contact at the taught approach speed (velocity scale) stopped with a hard jerk."""
    from geometry_msgs.msg import Pose
    ref, cur = Pose(), Pose()
    ref.orientation.w = cur.orientation.w = 1.0
    cur.position.y = 0.013                                    # START WAIT 13 mm away
    points, speed = approach_leg(cur, ref, 0.0, final=False)
    assert speed == 0.0 and len(points) == 1 and points[0].position.y == pytest.approx(START_TOUCH_SLOW_ZONE_M)
    cur.position.y = START_TOUCH_SLOW_ZONE_M
    points, speed = approach_leg(cur, ref, 0.0, final=True)
    assert speed == START_TOUCH_SLOW_APPROACH_M_S and points[-1] == ref
    assert approach_leg(cur, ref, 0.0, final=False) == (None, 0.0)        # already inside: slow leg only
    assert approach_leg(cur, ref, 0.01, final=True) == (None, 0.0)        # a set approach speed: one leg
    cur.position.y = 0.0002
    assert approach_leg(cur, ref, 0.0, final=True)[1] == 0.0               # too short for a TCP-speed leg


def test_after_the_retract_the_touch_is_judged_on_a_sample_sent_after_it_not_the_last_state_held():
    """2026-11-24 16:17 (H-beam 1G P2): the controller reactivation re-touched (DI4 ON 37.889), the retract freed
    the wire (Fastech OFF 38.127) but the GUI still held ON (~0.13 s input latency) and blocked ARC."""
    from construct_robot.application import scan_start_touch as sst
    host, _executor, _steps, contact = setup_probe()
    node, move = host.node, host.node.run_sequence_cartesian_motion.side_effect

    def late_off():
        time.sleep(0.15)                            # the OFF sample arrives after the retract returned
        node.node_touch_input_states["right"] = False
        node.fastech_touch_input_at = time.monotonic()

    def retract_holding_on(step, execute):
        if execute and step.get("path_kind") == "start_touch_retract":
            node.node_touch_input_states["right"] = True       # the last state held: the reactivation re-touch
            node.fastech_touch_input_at = time.monotonic()
            threading.Thread(target=late_off, daemon=True).start()
        return move(step, execute)
    node.run_sequence_cartesian_motion = Mock(side_effect=retract_holding_on)
    assert seek_start_touch(host, contact, True)[0]

    stuck = SimpleNamespace(node_touch_input_states={"right": True}, fastech_touch_input_at=time.monotonic() + 5)
    started = time.monotonic()
    assert sst.touch_released_after(stuck, time.monotonic(), timeout=0.1) is False      # really still ON: blocked
    assert time.monotonic() - started < 0.5
