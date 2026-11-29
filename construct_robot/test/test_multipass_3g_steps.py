"""3G multipass one stage at a time (operator 2026-11-12): start touch only (no ARC), the straight retreat, and the
Sequence Builder step panel's guards."""

import copy
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from geometry_msgs.msg import Pose

from construct_robot.application import multipass_3g_steps as steps3g
from construct_robot.core.sequence_model import WELD_SCENARIO_STAGE_ORDER, validate_managed_weld_sequence


def scenario(probe=True, scenario_id="weld-1"):
    rows = []
    for slot, stage in enumerate(WELD_SCENARIO_STAGE_ORDER, 1):
        row = {"type": "named_pose", "weld_scenario_id": scenario_id, "weld_scenario_stage": stage,
               "parallel_slot": slot, "planning_group": "right_manipulator"}
        if stage == "start_contact":
            row.update(type="motion", touch_guard=True, continue_after_touch=True, accept_initial_touch=False)
            if probe:
                row["start_touch_probe"] = {"speed_m_s": 0.0005, "max_descent_m": 0.01,
                                            "approach_clearance_m": 0.005}
        elif stage == "touch_output_off":
            row.update(type="digital_output", io_backend="fastech_ethernet", port=0, value=False)
        elif stage == "touch_output_on":
            row.update(type="digital_output", io_backend="fastech_ethernet", port=0, value=True)
        elif stage in ("arc_on", "arc_off"):
            row.update(type="digital_weld", command="on" if stage == "arc_on" else "off", duration=0.0)
        rows.append(row)
    return rows


def test_start_touch_only_keeps_the_approach_and_the_touch_and_no_arc():
    built = scenario()
    kept = steps3g.start_touch_only(built)
    assert [s["weld_scenario_stage"] for s in kept] == list(steps3g.START_TOUCH_ONLY_STAGES)
    assert not any(s["type"] == "digital_weld" for s in kept)
    assert all(s["start_touch_check_only"] for s in kept)
    assert kept[-1]["type"] == "digital_output" and kept[-1]["value"] is True        # touch sensor left ON
    assert "start_touch_check_only" not in built[0]                     # copies
    validate_managed_weld_sequence(kept)


def test_start_touch_only_needs_traverse_and_one_scenario():
    with pytest.raises(ValueError, match="Traverse"):
        steps3g.start_touch_only(scenario(probe=False))
    with pytest.raises(ValueError, match="one built weld scenario"):
        steps3g.start_touch_only(scenario() + scenario(scenario_id="weld-2"))
    with pytest.raises(ValueError, match="one built weld scenario"):
        steps3g.start_touch_only([])


def _pose(x, y, z):
    p = Pose()
    p.position.x, p.position.y, p.position.z = x, y, z
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = -0.248, -0.636, 0.731, 0.021
    return p


def test_retreat_goes_straight_out_toward_the_robot_only():
    current = _pose(0.0107, -1.8609, 0.9720)
    target = steps3g.retreat_target(current)
    assert (target.position.x, target.position.y, target.position.z) == pytest.approx((0.0107, -1.7609, 0.9720))
    assert target.orientation == current.orientation and current.position.y == pytest.approx(-1.8609)
    with pytest.raises(ValueError, match="toward the robot"):
        steps3g.retreat_target(current, up=(0.0, -1.0, 0.0))
    with pytest.raises(ValueError, match="toward the robot"):
        steps3g.retreat_target(current, up=(1.0, 0.2, 0.0))
    with pytest.raises(ValueError, match="distance"):
        steps3g.retreat_target(current, distance_m=0.5)


@pytest.fixture
def tk_root():
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    yield root
    root.destroy()


def make_panel(tk_root, position="3G", **host_overrides):
    from tkinter import ttk
    from construct_robot.gui.multipass_3g_steps_panel import Multipass3GStepsPanel
    import tkinter as tk
    host = SimpleNamespace(
        welding_position=position, sequence_running=False, execution_allowed=True, robot_connected={"right": True},
        keyboard_velocity_arm=None, log=Mock(), error=Mock(), post=lambda fn, *a: fn(*a),
        sequence_steps=[], refresh_sequence_table=Mock(), scan_cycle_traverse_enabled=tk.BooleanVar(value=True),
        taught_robot_poses={"weld_start": ("right_manipulator", (), (), _pose(0.011, -1.8633, 0.972))},
        node=SimpleNamespace(_current_tcp_pose=lambda group: _pose(0.011, -1.8600, 0.972)),
        precision_sensing_test_panel=Mock(), velocity_percent=tk.DoubleVar(value=30.0))
    for name, value in host_overrides.items():
        setattr(host, name, value)
    return Multipass3GStepsPanel(host, ttk.Frame(tk_root), position=position), host


def test_panel_start_touch_build_replaces_the_rows_with_the_touch_only(tk_root):
    panel, host = make_panel(tk_root, sequence_steps=[{"type": "sleep"}])
    host.build_sensed_weld_sequence = lambda: host.sequence_steps.extend(scenario())
    panel.build_start_touch()
    assert [s["weld_scenario_stage"] for s in host.sequence_steps] == list(steps3g.START_TOUCH_ONLY_STAGES)
    assert "스캔 START" in panel.status.get()
    host.scan_cycle_traverse_enabled.set(False)
    panel.build_start_touch()
    assert host.error.called and "Traverse" in panel.status.get()


def test_panel_start_touch_failure_restores_the_rows(tk_root):
    panel, host = make_panel(tk_root, sequence_steps=[{"type": "sleep"}])
    host.build_sensed_weld_sequence = lambda: host.sequence_steps.extend(scenario(probe=False))
    panel.build_start_touch()
    assert host.sequence_steps == [{"type": "sleep"}] and host.error.called


def test_panel_scan_refuses_inside_the_groove_and_only_in_3g(tk_root):
    panel, host = make_panel(tk_root)
    panel.scan()                                                     # TCP 3.3 mm off the taught START
    host.precision_sensing_test_panel.start_local_scan.assert_not_called()
    assert "0 홈 밖으로" in panel.status.get()
    host.node = SimpleNamespace(_current_tcp_pose=lambda group: _pose(0.011, -1.76, 0.972))
    panel.scan()
    host.precision_sensing_test_panel.start_local_scan.assert_called_once_with("3G")
    host.welding_position = "1G"
    panel.scan()
    assert host.precision_sensing_test_panel.start_local_scan.call_count == 1


def test_panel_touch_correction_follows_the_multipass_params(tk_root):
    from construct_robot.application import scan_cycle_params as scp
    params = scp.default_params("3G")
    panel, host = make_panel(tk_root, scan_cycle_params_3g_panel=SimpleNamespace(params=lambda: params),
                             build_groove_touch_3g=Mock(return_value=True))
    params["passes"][2]["groove_touch"] = False                     # off (the default, operator 21:1x)
    params["passes"][3]["groove_touch"] = True
    panel.pass_number.set(2)
    panel.build_touch_correction()
    host.build_groove_touch_3g.assert_not_called()
    panel.pass_number.set(3)
    panel.build_touch_correction()
    host.build_groove_touch_3g.assert_called_once_with(3)


def test_panel_retreat_moves_100_mm_out_without_the_touch_guard(tk_root, monkeypatch):
    import construct_robot.gui.multipass_3g_steps_panel as module

    class Inline:
        def __init__(self, target, daemon=None):
            self.target = target

        def start(self):
            self.target()
    monkeypatch.setattr(module.threading, "Thread", Inline)
    motions = []
    panel, host = make_panel(tk_root)
    host.node.run_sequence_cartesian_motion = lambda motion, execute: (motions.append((motion, execute)),
                                                                       (True, "ok"))[1]
    panel.retreat()
    motion, execute = motions[0]
    assert execute and motion["touch_guard"] is False and motion["allow_initial_touch_motion"] is True
    assert motion["points"][-1].position.y == pytest.approx(-1.8600 + 0.100)
    assert motion["velocity_scale"] <= module.RETREAT_VELOCITY_SCALE_MAX
    assert not panel.busy and "완료" in panel.status.get()
    # operator 2026-11-13: no Disable button - Keyboard Teaching is switched off and the button runs again after it
    host.keyboard_velocity_arm = "right"
    host._disable_keyboard_velocity_async = Mock()
    panel.retreat()
    assert len(motions) == 1 and "해제" in panel.status.get()
    host._disable_keyboard_velocity_async.assert_called_once_with()
    host.keyboard_velocity_arm = None
    host._after_keyboard_disabled()                                  # the handover finished: the retreat runs
    assert len(motions) == 2
    host.keyboard_jog_enabled = __import__("tkinter").BooleanVar(value=True)          # ticked but never switched on: just untick
    panel.retreat()
    assert len(motions) == 3 and not host.keyboard_jog_enabled.get()


def test_load_uses_only_the_newest_scans_pass_folder(tmp_path):
    """Operator 2026-11-13: step 3 right after the estimate loaded the previous scan's passes (the specimen had moved)."""
    scans, out = tmp_path / "scans", tmp_path / "out"

    def folder_for(scan):
        return out / f"scan_four_pass_{scan.name}_3G"

    def scan(name, estimate=True, passes=(1, 2, 3, 4)):
        d = scans / name
        (d / "hongik_estimate").mkdir(parents=True)
        (d / "scan.json").write_text("{}")
        if estimate:
            (d / "hongik_estimate" / "estimate.json").write_text("{}")
        folder_for(d).mkdir(parents=True, exist_ok=True)
        for k in passes:
            (folder_for(d) / f"pass_{k}.yaml").write_text("pass: 1\n")
        return d

    folder, why = steps3g.newest_scan_pass_folder(scans, folder_for)
    assert folder is None and "스캔 없음" in why
    old = scan("20261113-011517_scan")
    assert steps3g.newest_scan_pass_folder(scans, folder_for) == (folder_for(old), None)
    new = scan("20261113-012558_scan", estimate=False, passes=())
    folder, why = steps3g.newest_scan_pass_folder(scans, folder_for)
    assert folder is None and "추정" in why                       # estimating: not the old folder
    (new / "hongik_estimate" / "estimate.json").write_text("{}")
    (folder_for(new) / "pass_1.yaml").write_text("pass: 1\n")     # being written
    folder, why = steps3g.newest_scan_pass_folder(scans, folder_for)
    assert folder is None and "생성 중" in why
    for k in (2, 3, 4):
        (folder_for(new) / f"pass_{k}.yaml").write_text("pass: 1\n")
    assert steps3g.newest_scan_pass_folder(scans, folder_for) == (folder_for(new), None)
    # A recording directory exists before scan.json is saved. It must block
    # fallback to the previously completed scan (the 05:14 failure).
    (scans / "20261113-051444_scan").mkdir()
    folder, why = steps3g.newest_scan_pass_folder(scans, folder_for)
    assert folder is None and "저장" in why


def test_auto_plan_order_and_no_wait_after_the_last_pass():
    plan = steps3g.auto_plan()
    assert plan[:9] == [(1, s) for s in ("to_d", "scan", "params", "load", "build", "weld", "cut", "to_d", "wait_play")]
    assert plan[-1] == (3, "to_d") and (3, "wait_play") not in plan
    assert [k for k, s in plan if s == "weld"] == [1, 2, 3]
    with pytest.raises(ValueError):
        steps3g.auto_plan((2, 1))


def _auto(tk_root, monkeypatch, fail=None, position="3G"):
    # Exercise both modes through the same host API.
    """The runner with every host action faked; the polls run at once. fail: a stage whose action fails."""
    import construct_robot.gui.multipass_3g_auto as auto_mod
    panel, host = make_panel(tk_root, position=position)
    calls = []
    monkeypatch.setattr(auto_mod.messagebox, "askyesno", lambda *a, **k: True)
    monkeypatch.setattr(auto_mod, "EXECUTE_START_S", -1.0)
    runner = panel.auto
    monkeypatch.setattr(runner, "_poll", lambda check: runner._tick(check))
    scans = iter(range(10, 99))
    root = {"newest": "20261113-000000_scan"}

    class Root:
        def glob(self, _pattern):
            return [SimpleNamespace(name=root["newest"])]
    monkeypatch.setattr("construct_robot.io.scan_paths." + ("scan_results_root_3g" if position == "3G" else "scan_results_root"), lambda: Root())
    monkeypatch.setattr(steps3g, "newest_estimated_scan", lambda r: (Path(root["newest"]), None))

    def scan(from_auto=False):
        assert from_auto
        calls.append(("scan", panel._k()))
        root["newest"] = f"20261113-0000{next(scans)}_scan"
        sensing = host.precision_sensing_test_panel
        sensing.local_scan_result = {"status": "OK", "folder": root["newest"]}
        sensing.local_estimate_result = {"status": "OK", "scan_dir": root["newest"]}
        return fail != "scan"
    panel.scan = scan
    def load_pass():
        calls.append(("load", panel._k()))
        panel.pass_load_result = {"status": "OK", "scan_dir": root["newest"], "pass": panel._k()}
        return fail != "load"
    panel.load_pass = load_pass
    setattr(host, "scan_cycle_params_3g_panel" if position == "3G" else "scan_cycle_params_panel",
            SimpleNamespace(apply_pass=lambda k: calls.append(("params", k)) or True))
    host.sequence_model = SimpleNamespace(status="")

    def build():
        calls.append(("build",))
        host.sequence_steps = [{"type": "digital_weld"}]
    host.build_sensed_weld_sequence = build
    host.build_torch_clean_sequence = lambda cut_only: calls.append(("cut", cut_only)) or True

    def run_sequence(run_all, execute, confirmed=False):
        calls.append(("execute", confirmed))
        host.sequence_model.status = "stopped/failed: x" if fail == "weld" else "complete"
    host.run_sequence = run_sequence
    host.precision_sensing_test_panel = SimpleNamespace(busy=False, scan_point_path=lambda which: which)
    end = SimpleNamespace(joint_names=("j1",), positions=(0.1,), tcp=_pose(0.0, 0.0, 0.0))
    monkeypatch.setattr("construct_robot.application.direct_scan.load_scan_pose", lambda path: end)

    class Thread:
        def __init__(self, target, daemon):
            self.target = target

        def start(self):
            self.target()
    monkeypatch.setattr(auto_mod.threading, "Thread", Thread)
    host.node.run_sequence_named_pose = lambda step, execute: calls.append(("D", step["pose_name"])) or (True, "ok")
    host.node._current_tcp_pose = lambda group: _pose(0.011, -1.8000, 1.035 if position == "1G" else .972)    # 63 mm out of the groove
    return runner, host, calls


def test_auto_runs_p1_then_waits_at_d_for_play(tk_root, monkeypatch):
    runner, host, calls = _auto(tk_root, monkeypatch)
    runner.start()
    assert calls == [("D", "scan_end"), ("scan", 1), ("params", 1), ("load", 1), ("build",), ("execute", True), ("cut", True),
                     ("execute", True), ("D", "scan_end")]
    assert runner.active and runner.waiting_play            # P2 starts only on Play
    runner.play()
    assert calls[9:11] == [("scan", 2), ("params", 2)]
    runner.play()
    assert runner.active is False and calls[-1] == ("D", "scan_end")
    assert sum(c == ("execute", True) for c in calls) == 6 and ("scan", 3) in calls


def test_auto_stops_at_a_failed_weld_or_load(tk_root, monkeypatch):
    runner, host, calls = _auto(tk_root, monkeypatch, fail="weld")
    runner.start()
    assert runner.active is False and calls[-1] == ("execute", True) and ("cut", True) not in calls
    runner, host, calls = _auto(tk_root, monkeypatch, fail="load")
    runner.start()
    assert runner.active is False and calls[-1] == ("load", 1) and calls[0] == ("D", "scan_end")


@pytest.mark.parametrize('position,last', [('1G', 4), ('3G', 3)])
def test_p2_failure_keeps_pass_and_restart_never_repeats_p1(tk_root, monkeypatch, position, last):
    runner, host, calls = _auto(tk_root, monkeypatch, position=position)
    original_load = runner.panel.load_pass
    def load():
        ok = original_load()
        return ok and runner.panel._k() != 2
    runner.panel.load_pass = load
    runner.start()
    assert runner.waiting_play
    runner.play()
    assert not runner.active and runner.paused_at == (2, 'load')
    assert runner.panel.pass_number.get() == 2
    assert '재시작 대기' in runner.status.get()
    runner.panel.load_pass = original_load
    calls.clear()
    runner.start_selected()
    assert runner.plan[0] == (2, 'to_d')
    assert ('scan', 2) in calls and ('scan', 1) not in calls
    while runner.waiting_play:
        runner.play()
    assert not runner.active and runner.paused_at is None
    assert [k for action, *args in calls if action == 'scan' for k in args] == list(range(2,last+1))
    assert sum(c == ('execute', True) for c in calls) == 2*(last-1)
    assert f'P2→P{last}' in runner.status.get()


@pytest.mark.parametrize('position,last', [('1G', 4), ('3G', 3)])
def test_start_selected_last_pass_after_gui_restart(tk_root, monkeypatch, position, last):
    runner, host, calls = _auto(tk_root, monkeypatch, position=position)
    runner.panel.pass_number.set(last)
    runner.start_selected()
    assert not runner.active and not runner.waiting_play
    assert ('scan', last) in calls and ('scan', 1) not in calls
    assert sum(c == ('execute', True) for c in calls) == 2


@pytest.mark.parametrize('busy', ['motion','scan'])
def test_restart_waits_for_previous_operation(tk_root, monkeypatch, busy):
    runner, host, calls = _auto(tk_root, monkeypatch)
    runner.panel.pass_number.set(2)
    if busy == 'motion': runner._d_busy = True
    else: host.precision_sensing_test_panel.busy = True
    runner.start_selected()
    assert not runner.active and not calls


def test_restart_confirmation_warns_entire_pass_is_repeated_and_cancel_sends_nothing(tk_root, monkeypatch):
    runner, host, calls = _auto(tk_root, monkeypatch)
    runner.panel.pass_number.set(2)
    confirm = Mock(return_value=False)
    monkeypatch.setattr('construct_robot.gui.multipass_3g_auto.messagebox.askyesno', confirm)
    runner.start_selected()
    assert not runner.active and not calls
    message = confirm.call_args.args[1]
    assert 'P2 → P3' in message and '처음부터 다시 용접' in message


def test_auto_refuses_to_start_inside_the_groove(tk_root, monkeypatch):
    runner, host, calls = _auto(tk_root, monkeypatch)
    host.node._current_tcp_pose = lambda group: _pose(0.011, -1.8620, 0.972)     # 1.3 mm out of START
    runner.start()
    assert runner.active is False and calls == []


@pytest.mark.parametrize('position', ['1G', '3G'])
def test_confirmed_auto_start_clears_old_stop_but_next_stop_still_blocks(tk_root, monkeypatch, position):
    runner, host, calls = _auto(tk_root, monkeypatch, position=position)
    host.sequence_stop_requested = True
    runner.start()
    assert calls[0] == ('D', 'scan_end')
    assert runner.active and runner.waiting_play
    assert host.sequence_stop_requested is False
    before = list(calls)
    host.sequence_stop_requested = True
    runner.play()
    assert not runner.active and calls == before
    assert 'STOP 요청 감지' in runner.status.get()


def test_cancelled_auto_start_does_not_clear_stop(tk_root, monkeypatch):
    runner, host, calls = _auto(tk_root, monkeypatch)
    monkeypatch.setattr('construct_robot.gui.multipass_3g_auto.messagebox.askyesno', lambda *a, **kw: False)
    host.sequence_stop_requested = True
    runner.start()
    assert host.sequence_stop_requested and not runner.active and not calls


def test_d_worker_does_not_clear_stop_received_after_confirmed_start(tk_root, monkeypatch):
    from construct_robot.gui import multipass_3g_auto as auto_mod
    runner, host, calls = _auto(tk_root, monkeypatch)
    workers = []
    class DeferredThread:
        def __init__(self, target, daemon):
            self.target = target
        def start(self):
            workers.append(self.target)
    monkeypatch.setattr(auto_mod.threading, 'Thread', DeferredThread)
    runner._poll = lambda check: None
    runner.start()
    assert runner.active and len(workers) == 1
    host.sequence_stop_requested = True
    workers[0]()
    assert host.sequence_stop_requested and not calls
    runner._tick(lambda: True)
    assert not runner.active


def test_auto_waits_for_this_scan_and_applied_ik(tk_root, monkeypatch):
    runner, host, calls = _auto(tk_root, monkeypatch)
    polls = []
    runner._poll = polls.append
    runner._stage_started = time.monotonic()
    runner._stage_scan(1)
    sensing = host.precision_sensing_test_panel
    estimate = sensing.local_estimate_result
    scan_result = sensing.local_scan_result
    sensing.busy = True
    sensing.local_scan_result = None
    assert not polls[-1]()                      # old folder/new directory is insufficient
    sensing.busy = False
    sensing.local_scan_result = scan_result
    sensing.local_estimate_result = dict(estimate, scan_dir="old_scan")
    assert not polls[-1]()
    sensing.local_estimate_result = dict(estimate, status="PENDING")
    assert not polls[-1]()
    sensing.local_estimate_result = estimate
    assert polls[-1]()

    host._tcp_ik_batch = {"status": "pending", "error": None}
    runner._stage_params(1)
    assert not polls[-1]()
    runner._stage_load(1)
    assert not polls[-1]()                      # no Build while wait-pose q is still a seed
    assert ("build",) not in calls
    host._tcp_ik_batch["status"] = "ready"
    assert polls[-1]()
    host._tcp_ik_batch.update(status="failed", error="weld_wait IK failed")
    with pytest.raises(RuntimeError, match="weld_wait"):
        polls[-1]()


def test_auto_scan_failure_and_timeout_do_not_advance(tk_root, monkeypatch):
    runner, host, calls = _auto(tk_root, monkeypatch)
    polls = []
    runner._poll = polls.append
    runner._stage_started = time.monotonic()
    runner._stage_scan(1)
    sensing = host.precision_sensing_test_panel
    sensing.local_scan_result = {"status": "ERROR", "message": "scan failed"}
    with pytest.raises(RuntimeError, match="scan failed"):
        polls[-1]()
    sensing.busy = True
    runner._stage_started -= 901
    with pytest.raises(RuntimeError, match="끝나지"):
        polls[-1]()
    assert ("build",) not in calls


@pytest.mark.parametrize("outcome", ["ok", "error", "new_scan", "new_pass"])
def test_lazy_load_applies_only_requested_pass_and_rejects_stale_completion(tk_root, monkeypatch, outcome):
    from construct_robot.application import scan_four_pass as fp
    from construct_robot.gui import multipass_3g_steps_panel as mod
    scan = Path("/tmp/selected_scan")
    newest = [scan]
    monkeypatch.setattr(steps3g, "newest_estimated_scan", lambda root: (newest[0], None))
    host_load = Mock(return_value=True)
    panel, host = make_panel(tk_root, precision_sensing_test_panel=SimpleNamespace(busy=False, estimating=False),
                             load_scan_pass_3g=host_load, teaching_capture_provenance={})
    panel.pass_number.set(2)
    panel._params = lambda: {"passes": {2: {"groove_touch": False}}}
    callbacks = []
    host.post = lambda fn, *a: callbacks.append((fn, a))
    def generate(actual_scan, k):
        assert actual_scan == scan and k == 2
        if outcome == "error":
            raise ValueError("generation failed")
        return Path("/tmp/selected_pass")
    monkeypatch.setattr(fp, "ensure_scan_pass_3g", generate)
    monkeypatch.setattr(mod.threading, "Thread", lambda target, daemon: SimpleNamespace(start=target))
    assert panel.load_pass()
    assert panel.busy and panel.pass_load_result["status"] == "PENDING"
    host_load.assert_not_called()
    if outcome == "new_scan":
        newest[0] = Path("/tmp/new_scan")
    if outcome == "new_pass":
        panel.pass_number.set(3)
    fn, args = callbacks.pop()
    fn(*args)
    assert not panel.busy
    if outcome == "ok":
        host_load.assert_called_once_with(Path("/tmp/selected_pass"), 2)
        assert panel.pass_load_result["status"] == "OK"
    else:
        host_load.assert_not_called()
        assert panel.pass_load_result["status"] == "ERROR"


def test_auto_load_waits_for_generation_then_ik_and_stops_on_generation_error(tk_root, monkeypatch):
    runner, host, calls = _auto(tk_root, monkeypatch)
    polls = []
    runner._poll = polls.append
    runner._stage_started = time.monotonic()
    runner._stage_scan(1)
    assert polls[-1]()
    runner._stage_load(1)
    runner.panel.pass_load_result["status"] = "PENDING"
    assert not polls[-1]()
    runner.panel.pass_load_result.update(status="ERROR", message="generation failed")
    with pytest.raises(RuntimeError, match="generation failed"):
        polls[-1]()
    assert ("build",) not in calls


def test_1g_auto_runs_four_passes_and_waits_for_play_without_using_3g_sources(tk_root, monkeypatch):
    runner, host, calls = _auto(tk_root, monkeypatch, position='1G')
    host.scan_cycle_params_3g_panel = SimpleNamespace(apply_pass=Mock(side_effect=AssertionError('3G recipe')))
    paths = []
    host.precision_sensing_test_panel.scan_point_path = lambda which: paths.append(which) or which
    runner.start()
    for k in (1, 2, 3):
        assert runner.active and runner.waiting_play
        assert ('scan', k) in calls and ('scan', k + 1) not in calls
        runner.play()
    assert not runner.active and ('scan', 4) in calls
    assert sum(c == ('execute', True) for c in calls) == 8
    assert paths == ['local_end'] * 5
    assert all(k in (1, 2, 3, 4) for action, *rest in calls if action == 'params' for k in rest)
    host.scan_cycle_params_3g_panel.apply_pass.assert_not_called()


def test_1g_initial_clearance_uses_plate_up_not_3g_y(tk_root):
    panel, host = make_panel(tk_root, position='1G')
    start = _pose(0., -1.8, .5)
    assert panel.clearance_error(_pose(0., -1.8, .55), start) is None
    assert panel.clearance_error(_pose(0., -1.6, .51), start) is not None
    assert panel.clearance_error(start, None) is not None
    target = steps3g.retreat_target(start, position='1G')
    assert target.position.z == pytest.approx(.6) and target.position.y == start.position.y
    assert target.orientation == start.orientation
    with pytest.raises(ValueError):
        steps3g.retreat_target(start, up=(0., 1., 0.), position='1G')


def test_1g_start_touch_build_has_no_arc_rows(tk_root):
    panel, host = make_panel(tk_root, position='1G')
    rows = scenario()
    next(r for r in rows if r.get('start_touch_probe'))['start_touch_probe'] = dict(speed_m_s=.0005, max_descent_m=.01)
    host.build_sensed_weld_sequence = lambda: host.sequence_steps.extend(rows)
    panel.build_start_touch()
    assert host.sequence_steps and not any(r['type'] == 'digital_weld' for r in host.sequence_steps)
    assert '1G' in panel.status.get() and '−Z' in panel.status.get()


@pytest.mark.parametrize('change', ['mode', 'stop'])
def test_auto_does_not_advance_after_mode_change_or_stop(tk_root, monkeypatch, change):
    runner, host, calls = _auto(tk_root, monkeypatch, position='1G')
    runner.start()
    before = list(calls)
    if change == 'mode': host.welding_position = '3G'
    else: host.sequence_stop_requested = True
    runner.play()
    assert not runner.active and calls == before


def test_1g_auto_plan_has_no_last_play_wait_and_3g_keeps_three_passes():
    plan = steps3g.auto_plan(position='1G')
    assert plan[0] == (1, 'to_d') and plan[-1] == (4, 'to_d')
    assert [k for k, stage in plan if stage == 'wait_play'] == [1, 2, 3]
    assert [k for k, stage in plan if stage == 'weld'] == [1, 2, 3, 4]
    assert steps3g.auto_plan()[-1] == (3, 'to_d')


def test_1g_p4_conditions_apply_with_the_1g_pass4_posture_and_no_3g_labels(tk_root):
    import tkinter as tk
    from construct_robot.gui.scan_cycle_params_panel import ScanCycleParamsPanel
    from construct_robot.application import scan_cycle_params as scp
    panel = ScanCycleParamsPanel.__new__(ScanCycleParamsPanel)
    params = scp.default_params('1G')
    panel.position, panel.tag, panel.variant = '1G', '4-PASS PARAMS', None
    panel.params = lambda: params
    panel.status = tk.StringVar()
    values = scp.welding_tab_values(params, 4, '1G')
    panel.host = SimpleNamespace(welding_position='1G', sequence_running=False, active_weld_feedback_session=None,
                                save_welding_task_settings=Mock(), apply_pass_posture=Mock(), log=Mock(), error=Mock(),
                                **{key: Mock() for key in values})
    assert panel.apply_pass(4)
    for key, value in values.items():
        getattr(panel.host, key).set.assert_called_once_with(value)
    panel.host.apply_pass_posture.assert_called_once_with('pass4')   # operator 2026-11-22: 1G P1-P4 postures
    assert '1G' in panel.status.get() and 'P4' in panel.status.get()


def test_auto_start_after_an_earlier_stop_now_runs(tk_root, monkeypatch):
    """Operator 2026-11-13 19:17: STOP NOW at 19:15 left the stop flag set and the next confirmed start aborted at
    its first stage (P1 to D). A STOP before the start no longer counts; one during the run still does."""
    runner, host, calls = _auto(tk_root, monkeypatch)
    host.sequence_stop_requested = True
    runner.start()
    assert calls[0] == ("D", "scan_end") and runner.waiting_play


def test_stage_rows_map_runs_onto_the_shown_list():
    """Operator 2026-11-25: the multipass tabs list the whole run like the H-beam sequence tab."""
    rows = steps3g.auto_rows("3G")
    assert rows == steps3g.auto_plan() and len(rows) == 24
    weld = rows.index((2, "weld"))
    assert steps3g.run_rows(rows, weld, only=True) == [weld - 1, weld]          # its Build first
    assert steps3g.run_rows(rows, weld)[0] == weld - 1
    wait = rows.index((1, "wait_play"))
    assert steps3g.run_rows(rows, wait)[0] == rows.index((2, "scan"))
    with pytest.raises(ValueError):
        steps3g.run_rows(rows, wait, only=True)
    assert steps3g.run_rows(rows, 2, only=True) == [2] and rows[2] == (1, "params")
    plan = steps3g.auto_plan(range(2, 4))
    mapped = steps3g.pass_rows(rows, plan)
    assert mapped[0] == rows.index((1, "to_d"), 1) and [rows[r] for r in mapped[1:]] == plan[1:]
    assert steps3g.pass_rows(rows, steps3g.auto_plan()) == [r for r in range(len(rows))]


@pytest.mark.parametrize("position", ["1G", "3G"])
def test_the_tab_shows_the_stage_list_and_marks_progress(tk_root, monkeypatch, position):
    runner, host, calls = _auto(tk_root, monkeypatch, position=position)
    shown = runner.listbox.get(0, "end")
    assert len(shown) == len(steps3g.auto_rows(position)) and "D 자세로 이동" in shown[0]
    runner.start()
    assert runner.waiting_play
    wait = runner.stages.index((1, "wait_play"))
    shown = runner.listbox.get(0, "end")
    assert all(line.startswith("✓") for line in shown[:wait]) and shown[wait].startswith("▶")
    assert all(line.startswith(" ") for line in shown[wait + 1:])


def test_selected_stage_only_and_from_there(tk_root, monkeypatch):
    runner, host, calls = _auto(tk_root, monkeypatch)
    runner.start_row(runner.stages.index((2, "weld")), only=True)       # rebuild + weld that pass only
    assert calls == [("build",), ("execute", True)] and not runner.active
    calls.clear()
    runner.start_row(runner.stages.index((3, "load")))                  # no scan in this run: the newest one
    assert calls[0] == ("load", 3) and ("build",) in calls and calls[-1] == ("D", "scan_end")
    assert not runner.active and "P3→P3" in runner.status.get()
    calls.clear()
    runner.start_row(None)
    runner.start_row(runner.stages.index((1, "wait_play")), only=True)
    assert not calls and not runner.active


def test_a_failed_stage_is_selected_in_the_list_for_a_restart(tk_root, monkeypatch):
    runner, host, calls = _auto(tk_root, monkeypatch, fail="weld")
    runner.start()
    failed = runner.stages.index((1, "weld"))
    assert runner.listbox.curselection() == (failed,)
    calls.clear()
    runner.start_row(runner._selected(), only=True)
    assert calls == [("build",), ("execute", True)]


def test_a_wire_cut_started_alone_may_start_inside_the_groove(tk_root, monkeypatch):
    runner, host, calls = _auto(tk_root, monkeypatch)
    host.node._current_tcp_pose = lambda group: _pose(0.011, -1.8620, 0.972)     # 1.3 mm out of START
    runner.start_row(runner.stages.index((1, "cut")), only=True)
    assert calls == [("cut", True), ("execute", True)]
    calls.clear()
    runner.start_row(runner.stages.index((1, "scan")), only=True)
    assert not calls
