"""Bounded pre-ARC recovery: no hardware, no GUI and no automatic re-weld."""
import copy
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from geometry_msgs.msg import Pose

from construct_robot.application import prearc_recovery as recovery
from construct_robot.application.sequence_executor import SequenceExecutor
from test_sequence_executor import make_host as executor_host, run

MESSAGE = "weld_start_wait stopped by Fastech DI0 · sequence stopped"


def pose(x=0.0, y=-1.5, z=0.8):
    p = Pose()
    p.position.x, p.position.y, p.position.z = x, y, z
    p.orientation.w = 1.0
    return p


def make_recovery_host(monkeypatch):
    state = {"actual": pose(), "status": {
        "arc_ack": False, "wcr_detected": False, "feedback_current_a": 0, "wire_feed_m_min": 0,
        "welder_error": 0, "torch_collision": False, "db_unavailable": False, "output_state_name": "idle",
    }}
    node = SimpleNamespace(node_touch_input_states={"right": True}, fastech_touch_input_at=time.monotonic(),
        touch_guard_triggered=threading.Event(), touch_guard_stop_complete=threading.Event(), touch_guard_stop_success=True,
        wait_until_arm_stopped=Mock(return_value=True), cancel_active_motion=Mock())
    node.touch_guard_triggered.set()
    node.touch_guard_stop_complete.set()
    node._current_tcp_pose = lambda group: copy.deepcopy(state["actual"])
    status = lambda: dict(state["status"], timestamp_monotonic=time.monotonic())
    host = SimpleNamespace(node=node, welding_position="3G", sequence_stop_requested=False, execution_allowed=True,
        robot_connected={"right": True}, fastech_connected=True,
        hicomm_client=SimpleNamespace(connected=True, latest_status=status, snapshot=lambda: SimpleNamespace(command=0)),
        post=lambda callback,*args: callback(*args), log=Mock())
    moves = []

    def move(motion, execute):
        assert execute is True
        moves.append(copy.deepcopy(motion))
        state["actual"] = copy.deepcopy(motion["points"][-1])
        node.node_touch_input_states["right"] = False
        node.fastech_touch_input_at = time.monotonic()
        return True, "reached"

    node.run_sequence_cartesian_motion = move
    fresh = Mock(side_effect=lambda node,since: node.node_touch_input_states["right"])
    monkeypatch.setattr(recovery, "fresh_touch_state", fresh)
    target = pose(.03, -1.49, .85)
    step = dict(type="named_pose", tcp_pose=target, planning_group="right_manipulator", velocity_scale=.2,
                weld_scenario_id="P2", weld_scenario_stage="start_wait")
    contact = dict(type="motion", weld_scenario_id="P2", weld_scenario_stage="start_contact",
                   start_touch_probe={"search_up_world": [0, 1, 0]})
    # Tilted plate: outward must follow its plane, not World Y alone.
    weld = dict(type="motion", weld_scenario_id="P2", weld_scenario_stage="weld_motion",
                weld_plate_normal_world=[0.0, .98, .2])
    return host, state, moves, step, [step, contact, weld], fresh


def test_recovery_retreats_then_realigns_without_changing_target(monkeypatch):
    host, state, moves, step, steps, fresh = make_recovery_host(monkeypatch)
    before = copy.deepcopy(steps)
    current = copy.deepcopy(state["actual"])
    used = set()
    ok, message = recovery.recover_approach(host, steps, step, MESSAGE, used, set())
    assert ok, message
    assert steps == before and used == {"P2"}
    assert len(moves) == 3 and fresh.call_count == 3
    vector = np.array([0, .98, .2]); vector /= np.linalg.norm(vector)
    xyz = lambda p: np.array([p.position.x, p.position.y, p.position.z])
    np.testing.assert_allclose(xyz(moves[0]["points"][-1]) - xyz(current), vector * .010, atol=1e-12)
    assert moves[0]["points"][-1].orientation == current.orientation
    np.testing.assert_allclose(xyz(moves[1]["points"][-1]) - xyz(step["tcp_pose"]), vector * .010, atol=1e-12)
    assert moves[-1]["points"][-1] == step["tcp_pose"]
    assert moves[-1]["tcp_speed_m_s"] == .005
    assert [m["allow_initial_touch_motion"] for m in moves] == [True, False, False]
    assert all(m["touch_guard"] and m["collision_checking"] and not m["reuse_approved_plan"] for m in moves)
    assert recovery.recover_approach(host, steps, step, MESSAGE, used, set()) is None
    assert len(moves) == 3


@pytest.mark.parametrize("case", ["1G", "STOP", "after_arc", "unknown_arc", "used", "crater", "weld_motion",
                                  "start_contact", "planning_failure", "plate_groove_entry"])
def test_nonrecoverable_failure_never_moves(monkeypatch, case):
    host, state, moves, step, steps, fresh = make_recovery_host(monkeypatch)
    used, arc, message = set(), set(), MESSAGE
    if case == "1G": host.welding_position = "1G"
    if case == "STOP": host.sequence_stop_requested = True
    if case == "after_arc": arc.add("P2")
    if case == "unknown_arc": arc.add(None)
    if case == "used": used.add("P2")
    if case in ("crater", "weld_motion", "start_contact"): step["weld_scenario_stage"] = case
    if case == "planning_failure": message = "Cartesian path planning failed"
    if case == "plate_groove_entry": step["plate_groove_entry"] = True
    assert recovery.recover_approach(host, steps, step, message, used, arc) is None
    assert not moves


@pytest.mark.parametrize("case", ["stop_unconfirmed", "disconnect", "fault", "unknown_fault", "stale_touch",
                                  "arc_command", "output_active", "missing_current", "invalid_current", "invalid_feed",
                                  "missing_direction", "bad_direction",
                                  "touch_stays_on", "touch_unknown", "retreat_failed", "retry_touch", "STOP_after_retreat"])
def test_failed_recovery_never_continues_to_welding(monkeypatch, case):
    host, state, moves, step, steps, fresh = make_recovery_host(monkeypatch)
    if case == "stop_unconfirmed": host.node.touch_guard_stop_success = False
    if case == "disconnect": host.hicomm_client.connected = False
    if case == "fault": state["status"]["torch_collision"] = True
    if case == "unknown_fault": del state["status"]["welder_error"]
    if case == "stale_touch": host.node.fastech_touch_input_at -= 2
    if case == "arc_command": host.hicomm_client.snapshot = lambda: SimpleNamespace(command=1)
    if case == "output_active": state["status"]["output_state_name"] = "main_weld"
    if case == "missing_current": del state["status"]["feedback_current_a"]
    if case == "invalid_current": state["status"]["feedback_current_a"] = float("nan")
    if case == "invalid_feed": state["status"]["wire_feed_m_min"] = float("nan")
    if case == "missing_direction": steps[1].pop("start_touch_probe")
    if case == "bad_direction": steps[-1]["weld_plate_normal_world"] = [1, 0, 0]
    if case in ("touch_stays_on", "touch_unknown"):
        fresh.side_effect = None
        fresh.return_value = True if case == "touch_stays_on" else None
    original = host.node.run_sequence_cartesian_motion

    def move(motion, execute):
        result = original(motion, execute)
        if case == "retreat_failed": return False, "planning failed"
        if case == "retry_touch" and len(moves) == 3: return False, MESSAGE
        if case == "STOP_after_retreat": host.sequence_stop_requested = True
        return result

    host.node.run_sequence_cartesian_motion = move
    used = set()
    ok, message = recovery.recover_approach(host, steps, step, MESSAGE, used, set())
    assert not ok and "recovery stopped" in message
    assert used == {"P2"}
    expected = 3 if case == "retry_touch" else 1 if case in (
        "retreat_failed", "touch_stays_on", "touch_unknown", "STOP_after_retreat") else 0
    assert len(moves) == expected
    host.node.cancel_active_motion.assert_called()


def test_disconnect_during_recovery_cancels_motion(monkeypatch):
    host, state, moves, step, steps, fresh = make_recovery_host(monkeypatch)

    def move(motion, execute):
        host.hicomm_client.connected = False
        time.sleep(.12)
        return True, "action completed despite disconnect"

    host.node.run_sequence_cartesian_motion = move
    ok, message = recovery.recover_approach(host, steps, step, MESSAGE, set(), set())
    assert not ok
    host.node.cancel_active_motion.assert_called()


@pytest.mark.parametrize("mode", ["normal", "failed_retry", "parallel", "preview", "fake", "after_arc"])
def test_executor_recovery_does_not_restart_sequence_or_repeat_arc(monkeypatch, mode):
    host, executor = executor_host(welding_position="3G", fake_arc=mode == "fake")
    host.node.run_sequence_named_pose = Mock(return_value=(False, MESSAGE))
    attempt = Mock(return_value=(mode != "failed_retry", "recovery result"))
    monkeypatch.setattr(recovery, "recover_approach", attempt)
    step = dict(type="named_pose", planning_group="right_manipulator", weld_scenario_id="P2",
                weld_scenario_stage="start_wait", parallel_slot=1)
    arc = dict(type="digital_weld", command="on", settings={}, weld_scenario_id="P2",
               weld_scenario_stage="arc_on", parallel_slot=2)
    steps = [step, arc]
    if mode == "parallel": steps.insert(1, dict(type="head_motion", parallel_slot=1))
    if mode == "after_arc":
        arc["parallel_slot"], step["parallel_slot"] = 0, 1
        steps = [arc, step]
        # Exercise the real eligibility check at the executor's tracked boundary.
        attempt.side_effect = lambda h,s,row,msg,used,arcs: (
            (True, "unexpected retry") if recovery.eligible(h,row,msg,used,arcs) else None)
    run(executor, steps, execute=mode != "preview")
    if mode == "normal":
        attempt.assert_called_once()
        host._sequence_finished.assert_called_once_with(True, "complete")
        host._execute_hicomm_weld.assert_called_once()  # original next step only
        host.hicomm_client.inhibit_outputs.assert_not_called()
    else:
        assert host._sequence_finished.call_args.args[0] is False
        if mode in ("parallel", "preview", "fake"):
            attempt.assert_not_called()
        assert host._execute_hicomm_weld.call_count == (1 if mode == "after_arc" else 0)


def test_replanned_alignment_stays_outside_measured_contact_plane(monkeypatch):
    host, state, moves, step, steps, fresh = make_recovery_host(monkeypatch)
    steps[-1]['weld_plate_normal_world'] = [0, 1, 0]
    step['tcp_pose'].position.y = state['actual'].position.y - .008
    stopped = copy.deepcopy(state['actual'])
    target = copy.deepcopy(step['tcp_pose'])
    ok, message = recovery.recover_approach(host, steps, step, MESSAGE, set(), set())
    assert ok, message
    # Old target + 10 mm left just 2 mm clearance; use measured contact + 10.
    for motion in moves[:2]:
        assert motion['points'][-1].position.y == pytest.approx(stopped.position.y + .010)
    assert moves[1]['points'][0] == moves[0]['points'][-1]
    assert moves[2]['points'][0] == moves[1]['points'][-1]
    assert moves[-1]['points'][-1] == target
