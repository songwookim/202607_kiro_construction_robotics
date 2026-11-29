"""Check the GUI workflow's files and supervised process contract."""

from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from launch import LaunchContext
from launch.actions import ExecuteProcess, IncludeLaunchDescription

from construct_robot.application.hbeam_sensing import (
    HBeamCommand, HBeamFiles, confirm_channel, current_correction, freeze_touch_records, latest_touch_correction,
    pending_arrival, touch_candidate,
)
from construct_robot.application.hbeam_weld_reference import source_record
from construct_robot.gui.hbeam_sensing_panel import HBeamSensingPanel
from construct_robot.gui.weld_action_gui import WeldActionGui


def write_report(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return path


def test_hbeam_tabs_keep_development_and_manual_scan(monkeypatch):
    import tkinter as tk

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    try:
        root.withdraw()
        monkeypatch.setattr(HBeamFiles, "captures", lambda _: {})
        monkeypatch.setattr(HBeamFiles, "placement_matches_teach", lambda *_: False)
        monkeypatch.setattr(HBeamSensingPanel, "_load_landmarks", lambda _: None)
        gui = SimpleNamespace(root=root, hbeam_mode="real", execution_allowed=False)
        panel = HBeamSensingPanel(gui, root)
        panel.install_development()
        notebook = panel.development_parent.master
        development, setup = notebook.tabs()
        assert notebook.tab(development, "text") == "14번 시퀀스 기반 개발"
        assert notebook.tab(setup, "text") == "설치·기존 센싱"
        assert panel.development.listbox.size() == 39
        assert str(panel.run_box).startswith(f"{setup}.")
        assert str(panel.scan_move).startswith(f"{setup}.")
    finally:
        root.destroy()


def test_gui_lists_acquisitions_and_uses_only_current_touch_correction(tmp_path):
    files = HBeamFiles(tmp_path, "web")
    root = files.work / "runs"
    result = write_report(root / "older" / "LAB_HBEAM_RESULT.json", {"joint": "web", "capture": {"status": "OK"}})
    write_report(root / "newer" / result.name, {"joint": "web", "capture": {"status": "DRY_RUN"}})
    assert files.captures() == {"older": result}
    touches = result.parent / "gui_touches.yaml"
    touches.write_text("records: []")
    measured = write_report(result.parent / "ends/measured_joint.json", {"endpoints_ready": True})
    correction = {"records": {"sha256": sha256(touches.read_bytes()).hexdigest()},
                  "reference_scan": {"measured_joint": {"sha256": sha256(measured.read_bytes()).hexdigest()}}}
    write_report(result.parent / "gui_correction.json", correction)
    assert current_correction(result) == correction
    touches.write_text("records: [new]")
    assert current_correction(result) == {}


@pytest.fixture
def touch_scan(tmp_path):
    def create(name, *, joint="top_flange", yaw=1, length=18, design="design", stamp=None):
        run = tmp_path / "top_flange" / "runs" / name
        model = run / "robot/robot_description.urdf"
        model.parent.mkdir(parents=True)
        model.write_text("<robot />")
        result = write_report(run / "LAB_HBEAM_RESULT.json", {"joint": joint, "capture": {"status": "OK"}})
        write_report(run / "capture.json", {"out_dir": str(run)})
        write_report(run / "run_log.json", {"plan": {"arm_configuration": {"chosen": "w2neg", "tool_yaw_along_SE": yaw}}})
        spec = write_report(run / "joint_spec.json", {"scene": {"model": {"sha256": design}},
                                                    "groove": {"type": "bevel"}, "length_mm": 200})
        write_report(run / "ends/request.json", {"joint_spec": source_record(spec), "base_frame": "base",
                                                "tcp_frame": "tcp", "wire": {"length_mm": length},
                                                "tcp_from_wire_mm": [0, 0, length]})
        measured = write_report(run / "ends/measured_joint.json", {"endpoints_ready": True})
        if stamp is not None:
            records = run / "gui_touches.yaml"
            records.write_text(f"records: [{stamp}]")
            snapshot = freeze_touch_records(result, records)
            path = write_report(run / "gui_correction.json", {
                "schema": "hongik.lab_hbeam_touch_correction/2", "joint": joint, "wire_mm": length,
                "frame": "base", "tcp_frame": "tcp", "robot_model_sha256": source_record(model)["sha256"],
                "points": [{"end": end, "record": {"label": label}}
                           for end, label in zip(("S", "E"), ("end_a", "end_b"))],
                "records": source_record(snapshot),
                "reference_scan": {"result": source_record(result), "measured_joint": source_record(measured)},
            })
            os.utime(path, (stamp, stamp))
        return result
    return create


def test_a_new_scan_uses_latest_calculated_correction_and_keeps_it_during_teaching(touch_scan):
    first = touch_scan("1", stamp=1)
    second = touch_scan("2", stamp=2)
    new_scan = touch_scan("3")

    assert latest_touch_correction(new_scan)[0] == second.with_name("gui_correction.json")
    second.with_name("gui_touches.yaml").write_text("records: [new_a]")
    assert latest_touch_correction(new_scan)[0] == second.with_name("gui_correction.json")
    os.utime(first.with_name("gui_correction.json"), (3, 3))
    assert latest_touch_correction(new_scan)[0] == first.with_name("gui_correction.json")


@pytest.mark.parametrize("incompatible", [{"joint": "web"}, {"yaw": -1}, {"length": 22}, {"design": "other_design"}])
def test_latest_correction_uses_only_compatible_source_scans(touch_scan, incompatible):
    valid = touch_scan("1", stamp=1)
    touch_scan("2", stamp=2, **incompatible)
    new_scan = touch_scan("3")
    assert latest_touch_correction(new_scan)[0] == valid.with_name("gui_correction.json")


@pytest.mark.parametrize("anchor", ["S", "E"])
def test_one_observed_end_anchors_a_fixed_length_touch_candidate(anchor):
    estimate = {"status": "SENSING_INCOMPLETE", "endpoints_ready": False, "passes": []}
    request = {"stage": "pre_weld", "base_frame": "base"}
    measured = {
        "estimator": "design_placement", "frame": "base", "nominal_length_m": .29,
        "length_source": "declared_design", "centerline": {"u": [0., 0., -1.]},
        "ends": {
            "S": {"observed": anchor == "S", "located": True, "point_m": [0., 0., .29]},
            "E": {"observed": anchor == "E", "located": True, "point_m": [0., 0., 0.]},
        },
        "end_observation": {"length_tolerance_m": 0, "offsets_m": [.005, .005],
                            "ends": [{"shift_m": .00525}, {"shift_m": .00525}]},
    }
    result = touch_candidate(estimate, measured, request)
    assert result["touch_ready"] and not result["endpoints_ready"]
    assert not result["passes"]
    assert result["touch_candidate"]["observed_end"] == anchor
    assert result["task_ends"]["S"]["point_base_mm"] == pytest.approx([0., 0., 289.75])
    assert result["task_ends"]["E"]["point_base_mm"] == pytest.approx([0., 0., -.25])
    assert touch_candidate(estimate, measured, {**request, "stage": "post_weld"}) is None
    measured["ends"][anchor]["observed"] = False
    assert touch_candidate(estimate, measured, request) is None


def test_new_teaching_requires_a_new_placement(tmp_path):
    files = HBeamFiles(tmp_path, "top_flange")
    files.work.mkdir()
    files.teach.write_text("previous teaching")
    digest = sha256(files.teach.read_bytes()).hexdigest()
    site_placement = tmp_path / "placement.yaml"
    site_placement.write_text("previous site placement")
    write_report(files.placement, {"lab_teach_placement": {
        "teach_file": {"sha256": digest},
        "placement_declaration": {"sha256": sha256(site_placement.read_bytes()).hexdigest()},
    }})
    assert files.placement_matches_teach(site_placement)
    site_placement.write_text("new site placement")
    assert not files.placement_matches_teach(site_placement)
    files.teach.write_text("new teaching")
    assert not files.placement_matches_teach()


def test_scan_reports_keyboard_and_controller_blockers(tmp_path):
    files = HBeamFiles(tmp_path, "top_flange")
    files.work.mkdir()
    files.teach.touch()
    files.reference.touch()
    panel = HBeamSensingPanel.__new__(HBeamSensingPanel)
    panel.placed = False
    panel.confirm_service = SimpleNamespace(service_is_ready=lambda: True)
    panel.gui = gui = SimpleNamespace(
        hbeam_mode="real", robot_connected={"right": True}, sequence_running=False,
        node=SimpleNamespace(motion_requests_active=lambda: False, precision_sensing_test=SimpleNamespace(busy=False)),
        robot_power_busy=False, seam_auto_running=False,
        scanner_connection_panel=SimpleNamespace(busy=False, live=SimpleNamespace(active=False)),
        keyboard_jog_enabled=SimpleNamespace(get=lambda: True), keyboard_velocity_arm="right",
        keyboard_velocity_switching=False,
    )

    assert "배치를 계산" in panel._scan_blocker(files)
    panel.placed = True
    assert "Keyboard Teaching을 끈 뒤" in panel._scan_blocker(files)
    gui.keyboard_jog_enabled.get = lambda: False
    assert "컨트롤러 전환" in panel._scan_blocker(files)
    gui.keyboard_velocity_arm = None
    assert not panel._scan_blocker(files)


def test_return_uses_executed_arrival_and_ignores_plan_only_results(tmp_path):
    result = tmp_path / "LAB_HBEAM_RESULT.json"
    arrivals = tmp_path / "arrivals"
    name = "LAB_HBEAM_ARRIVE.json"
    plan = {"command": "arrive", "plan": {"waypoints": [1]}}
    sent = write_report(arrivals / "1" / name, {**plan, "moves": [{"executed": True}]})
    write_report(arrivals / "2" / name, {**plan, "dry_run": True})
    write_report(arrivals / "3" / name, {**plan, "message": "nothing sent", "moves": []})
    assert pending_arrival(result) == sent
    write_report(sent.with_name("LAB_HBEAM_LEAVE.json"), {"status": "OK"})
    assert pending_arrival(result) is None


def test_cli_waits_for_current_approval_prompt(tmp_path, monkeypatch):
    tool = tmp_path / "hbeam"
    tool.write_text('#!/bin/sh\nprintf "READY: type RUN to descend\\n"\nread -r reply\n'
                    'test "$reply" = RUN && test "$HONGIK_HBEAM_INHERIT_DOMAIN:$ROS_DOMAIN_ID" = 1:93\n')
    tool.chmod(0o755)
    monkeypatch.setenv("ROS_DOMAIN_ID", "93")
    command = HBeamCommand(tool)
    assert not command.send("RUN")
    assert command.run(("arrive",), lambda line: confirm_channel("arrive", line) == "stdin" and command.send("RUN")) == 0
    assert confirm_channel("run", "CONFIRM bf_approach: send the planned move?") == "service"
    assert confirm_channel("run", " -> in another terminal: ros2 service call") is None


def test_scan_approval_can_retry_connection_but_sends_once_per_prompt():
    messages = []
    requests = []
    future = SimpleNamespace(add_done_callback=lambda _callback: None)
    panel = HBeamSensingPanel.__new__(HBeamSensingPanel)
    panel.gui = SimpleNamespace(execution_allowed=True)
    panel.command = object()
    panel.stopping = False
    panel.confirmation = "service"
    panel.full_scan_confirmation = True
    panel.status = SimpleNamespace(set=messages.append)
    panel._controls = lambda: None
    panel.confirm_service = SimpleNamespace(service_is_ready=lambda: False)
    panel.confirm_service.call_async = lambda request: (requests.append(request.data) or future)

    panel._confirm()
    assert panel.confirmation == "service"
    assert not requests
    assert "연결" in messages[-1]

    panel.confirm_service.service_is_ready = lambda: True
    panel._confirm()
    panel._confirm()
    assert requests == [True]
    assert panel.confirmation is None


def test_hbeam_gui_configuration_reuses_one_moveit_stack(tmp_path, monkeypatch):
    path = Path(__file__).parents[1] / "launch/weld_action_gui.launch.py"
    spec = importlib.util.spec_from_file_location("hbeam_gui_launch_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    context = LaunchContext()
    context.launch_configurations.update({name: default for name, default, _ in module.LAUNCH_ARGUMENTS})
    tool = tmp_path / "hbeam"
    tool.touch()
    (tmp_path / "env.bash").touch()
    site = tmp_path / "site.yaml"
    placement = tmp_path / "placement.yaml"
    placement.touch()
    site.write_text("placement: placement.yaml\n")
    monkeypatch.setenv("CONSTRUCT_HBEAM_TOOL", str(tool))
    monkeypatch.setenv("HONGIK_HBEAM_PREFIX", str(tmp_path))
    monkeypatch.setenv("HONGIK_HBEAM_SITE", str(site))

    for mode, use_fake in (("real", "false"), ("simulation", "true")):
        context.launch_configurations.update({f"use_fake_{side}_hardware": use_fake for side in ("left", "right", "head")})
        actions = module._motion_stack(context, "moveit.launch.py")
        server, = (action for action in actions if isinstance(action, ExecuteProcess))
        moveit, = (action for action in actions if isinstance(action, IncludeLaunchDescription))
        args = dict(moveit.launch_arguments)
        assert all(args[f"use_fake_{side}_hardware"] == use_fake for side in ("left", "right", "head"))
        assert "hbeam_dynamic_scene" not in args
        assert args["hbeam_placement"] == str(placement)
        assert [item.perform(context) for word in server.cmd[1:] for item in word] == ["server", "--mode", mode]

    context.launch_configurations["robot_model"] = "hongik_v4"
    legacy = module._motion_stack(context, "moveit.launch.py")
    assert not any(isinstance(action, ExecuteProcess) for action in legacy)


def test_shared_robot_operation_restores_other_tabs_when_done():
    class Notebook:
        def __init__(self, selected, states):
            self.selected, self.states = selected, states

        def select(self):
            return self.selected

        def tabs(self):
            return tuple(self.states)

        def tab(self, name, option=None, *, state=None):
            if state is not None:
                self.states[name] = state
            return self.states[name]

    main = Notebook("tasks", {"connection": "normal", "tasks": "normal", "diagnostics": "disabled"})
    tasks = Notebook("hbeam", {"weld": "normal", "scan": "normal", "hbeam": "normal"})
    gui = SimpleNamespace(operator_notebook=main, task_notebook=tasks, _hbeam_navigation_locks=[])
    WeldActionGui.lock_hbeam_navigation(gui, True)
    assert main.states == {"connection": "disabled", "tasks": "normal", "diagnostics": "disabled"}
    assert tasks.states == {"weld": "disabled", "scan": "disabled", "hbeam": "normal"}
    WeldActionGui.lock_hbeam_navigation(gui, False)
    assert main.states == {"connection": "normal", "tasks": "normal", "diagnostics": "disabled"}
    assert all(state == "normal" for state in tasks.states.values())


def test_step_output_also_goes_to_the_terminal_log():
    """Operator 2026-11-23: the H-beam step output is printed in the GUI's terminal (ROS logger) as well."""
    from types import SimpleNamespace
    from unittest.mock import Mock
    from construct_robot.gui.hbeam_sensing_panel import HBeamSensingPanel
    logger = Mock()
    posted = []
    gui = SimpleNamespace(node=SimpleNamespace(get_logger=lambda: logger, wait_until_arm_stopped=lambda *a, **k: True),
                          post=lambda fn, *a: posted.append((fn, a)))
    panel = SimpleNamespace(gui=gui, _line=Mock(), _finished=Mock())
    panel._terminal = lambda step, line: HBeamSensingPanel._terminal(panel, step, line)

    class Command:
        def run(self, args, on_line):
            on_line("RESULT: OK - placed")
            return 0
    HBeamSensingPanel._worker(panel, Command(), ("place", "--joint", "top_flange"), False)
    lines = [c.args[0] for c in logger.info.call_args_list]
    assert lines[:2] == ["[H-beam place] $ hbeam place --joint top_flange", "[H-beam place] RESULT: OK - placed"]
    assert lines[2].startswith("[H-beam place] exit code 0 · total ")
    assert [fn for fn, _a in posted] == [panel._line, panel._finished]


def test_a_saved_teach_updates_the_hbeam_params_scan_postures(tmp_path):
    """Operator 2026-11-23: the i / s / e teach goes into H-BEAM PARAMS (hbeam_scan_postures) every time."""
    from types import SimpleNamespace
    from unittest.mock import Mock
    from construct_robot.gui.hbeam_sensing_panel import HBeamSensingPanel
    teach = tmp_path / "kiro_teach.yaml"
    teach.write_text("x: 1\n")
    sense = SimpleNamespace(save_teach=Mock())
    command = object()
    panel = SimpleNamespace(command=command, step="teach", stopping=False, confirmation=None, teach_ready=True,
                            gui=SimpleNamespace(hbeam_sense_pose_panel=sense, lock_hbeam_navigation=Mock()),
                            status=Mock(), reload_results=Mock(),
                            files=SimpleNamespace(joint="top_flange", teach=teach))
    HBeamSensingPanel._finished(panel, command, 0)
    sense.save_teach.assert_called_once_with("1G")
    panel.command, panel.step, panel.files.joint = command, "teach", "web"
    HBeamSensingPanel._finished(panel, command, 1)                     # a failed teach changes nothing
    sense.save_teach.assert_called_once_with("1G")


def test_1g_keeps_its_wrist_pin_and_3g_uses_teaching_or_the_rescan_baseline(tmp_path):
    files = HBeamFiles(tmp_path, "top_flange")
    files.work.mkdir()
    files.teach.write_text("teaching")
    site = tmp_path / "placement.yaml"
    site.write_text("site")
    write_report(files.placement, {"lab_teach_placement": {
        "teach_file": {"sha256": sha256(files.teach.read_bytes()).hexdigest()},
        "placement_declaration": {"sha256": sha256(site.read_bytes()).hexdigest()}}})
    started = []
    panel = HBeamSensingPanel.__new__(HBeamSensingPanel)
    var = lambda value: SimpleNamespace(get=lambda: value)
    panel.__dict__.update(folder=var(str(tmp_path)), joint=var("상부 플랜지 (1G)"), site_placement=site, arrival=None,
                          p1_baseline=tmp_path / "LAB_HBEAM_RESULT.json", captures={}, run_name=var(""),
                          _start=lambda step, *a, **k: started.append((step, a)))
    panel._scan(False)
    args = list(map(str, started[-1][1]))
    assert args[args.index("--arm-configuration") + 1] == "w2neg"

    web = HBeamFiles(tmp_path, "web")
    web.work.mkdir()
    web.teach.write_bytes(files.teach.read_bytes())
    web.placement.write_bytes(files.placement.read_bytes())
    panel.joint = var("웨브 (3G)")
    panel._scan(False)
    args = list(map(str, started[-1][1]))
    assert args[args.index("--joint") + 1] == "web"
    assert "--arm-configuration" not in args
    panel._scan(False, post_p1=True)
    assert "--arm-configuration" not in map(str, started[-1][1])
