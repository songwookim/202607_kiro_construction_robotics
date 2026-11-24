import copy
from types import SimpleNamespace

import numpy as np
import pytest
from geometry_msgs.msg import Pose

from construct_robot.application import plate_weld
from construct_robot.core.scan_reference import SeamFrame, matrix_quat, quat_matrix
from construct_robot.io.teaching_yaml import atomic_yaml


@pytest.mark.parametrize("position", ["1G", "3G"])
def test_flat_plate_workflow_transfers_both_touches_and_scans_an_aligned_route(tmp_path, monkeypatch, position):
    if position == "1G":
        axis, normal = np.eye(3)[[0, 2]]
    else:
        axis, normal = np.eye(3)[[2, 1]]
    frame = SeamFrame.from_estimate(axis, normal)
    q = matrix_quat(np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]))
    rotation = quat_matrix(q) if position == "1G" else np.eye(3)
    translation = np.array([.011, .002, .003])
    root = {"k": 1, "aim_start": np.zeros(3), "aim_goal": axis * .2}
    reference_detail = {"frame": frame, "bevel_sign_w": 1, "passes": [root]}
    new_detail = {"frame": SeamFrame.from_estimate(rotation @ axis, rotation @ normal), "bevel_sign_w": 1,
                  "passes": [{"k": 1, "aim_start": translation, "aim_goal": rotation @ root["aim_goal"] + translation}]}
    # The 1G route used in the field is near the reference. The 90-degree synthetic transform tests frame algebra only.
    monkeypatch.setattr(plate_weld.scan_four_pass, "check_seam_turn", lambda *_: None)
    route = [tmp_path / side for side in ("c.yaml", "d.yaml")]
    for path in route:
        path.write_text("teaching")
    calibration = tmp_path / "calibration.yaml"
    calibration.write_text("calibration")
    reference = {"route": [plate_weld.file_record(path) for path in route], "wire_tcp_m": [0., 0., .018],
                 "calibration": plate_weld.file_record(calibration),
                 "root_wire_world_m": {"start": [0., 0., 0.], "goal": (axis * .2).tolist()}}
    ref_path = tmp_path / "reference.yaml"
    atomic_yaml(ref_path, reference)
    desired = {"start": [0., .002, .001], "goal": [.003, -.001, .004]}
    for end, adjust in desired.items():
        pose = Pose()
        pose.orientation.w = 1.
        point = reference["root_wire_world_m"][end] + frame.to_world(adjust) - [0., 0., .018]
        pose.position.x, pose.position.y, pose.position.z = point
        plate_weld.record_touch(ref_path, end, pose)
    offsets = plate_weld.touch_offsets(ref_path, reference, reference_detail)
    for end in desired:
        np.testing.assert_allclose(offsets[end], desired[end], atol=1e-12)
    monkeypatch.setattr(plate_weld, "validate_reference", lambda *_: (reference, reference_detail))
    monkeypatch.setattr(plate_weld.scan_correction, "load_estimate_detail", lambda *_: new_detail)
    passes = plate_weld.passes_for(position)
    posture = {"source": tmp_path / "posture.yaml", "states": {
        end: {"orientation_xyzw": [0., 0., 0., 1.], "names": [], "positions": [],
              "position_m": axis * station}
        for end, station in (("weld_start", 0.0), ("weld_end", 0.2))}}
    monkeypatch.setattr(plate_weld, "load_pass_posture_poses", lambda *_: copy.deepcopy(posture))
    monkeypatch.setattr(plate_weld, "scan_record", lambda folder: {"folder": str(folder), "files": []})
    measured_paths = [tmp_path / f"aligned-{i}" for i in range(2)]
    for path in measured_paths:
        path.write_text("aligned teaching")

    def aligned(paths, run, r, t):
        assert paths == route
        np.testing.assert_allclose(r, rotation, atol=1e-12)
        np.testing.assert_allclose(t, translation, atol=1e-12)
        return measured_paths

    monkeypatch.setattr(plate_weld, "aligned_route", aligned)
    stages = []

    def capture(stage, paths, use_ik):
        stages.append(stage)
        assert (paths, use_ik) == ((route, False) if stage == "initial" else (measured_paths, True))
        return tmp_path / stage

    def export(scan, old_correction, *, out_dir, plate_offsets, plate_postures, **kwargs):
        assert scan == tmp_path / "correction"
        assert old_correction is None and kwargs["archive"] is False and kwargs["passes"] == passes
        for end in desired:
            np.testing.assert_allclose(plate_offsets[end], desired[end], atol=1e-12)
        for k in passes:
            np.testing.assert_allclose(quat_matrix(plate_postures[k]["states"]["weld_end"]["orientation_xyzw"]),
                                       rotation, atol=1e-12)
            atomic_yaml(out_dir / f"pass_{k}.yaml", {"pass": k})
        return out_dir, {k: {} for k in passes}

    monkeypatch.setattr(plate_weld.scan_four_pass, "write_four_pass_teaching", export)
    recipe = {k: {"weld_current_raw": 190 + k} for k in passes}
    output = plate_weld.run_production(tmp_path, ref_path, None, position, recipe, capture, check_cancel=lambda: None,
                                       fitted_touches=plate_weld.touch_records(ref_path))
    assert stages == ["initial", "correction"]
    report = plate_weld.read_yaml(output)
    assert [report["passes"][k]["recipe"] for k in passes] == list(recipe.values())
    with pytest.raises(ValueError, match="터치 기록이 달라졌습니다"):
        plate_weld.run_production(tmp_path, ref_path, None, position, recipe, capture, check_cancel=lambda: None,
                                  fitted_touches=[])
    assert stages == ["initial", "correction"]

    after = tmp_path / "after"
    after.mkdir()
    tracked = []

    def rescan(stage, paths, use_ik):
        assert (stage, paths, use_ik) == ("after_p1", measured_paths, True)
        return after / stage

    monkeypatch.setattr(plate_weld, "aligned_route", lambda *a: measured_paths)

    def remaining(scan, correction, *, out_dir, passes, plate_after_pass, **kwargs):
        assert scan == after / "after_p1" and plate_after_pass == 1
        tracked.extend(passes)
        for k in passes:
            atomic_yaml(out_dir / f"pass_{k}.yaml", {"pass": k, "measured_after": 1})
        return out_dir, {k: {} for k in passes}

    monkeypatch.setattr(plate_weld.scan_four_pass, "write_four_pass_teaching", remaining)
    result = plate_weld.run_rescan(after, output, None, position, 1, rescan, check_cancel=lambda: None)
    updated = plate_weld.read_yaml(result)
    assert tracked == list(passes[1:])
    assert updated["passes"][1] == report["passes"][1]
    assert updated["completed_pass"] == 1
    assert updated["passes"][2]["file"] != report["passes"][2]["file"]
    with pytest.raises(ValueError, match="순서대로"):
        plate_weld.run_rescan(after, result, None, position, 3, rescan, check_cancel=lambda: None)


def test_plate_joint_path_refuses_winding_and_crossing_the_wrist_singularity():
    from construct_robot.core.plate_motion import check_plate_joint_path

    names = [f"right_manipulator_joint{i}" for i in range(1, 7)]
    start = [280, 65, 100, 190, 30, 95]
    end = [300, 60, 125, 200, 60, 90]
    check_plate_joint_path(names, np.radians([start, end]))
    with pytest.raises(ValueError, match="이동량"):
        check_plate_joint_path(names, np.radians([start, [280, 65, 100, 350, 30, 95], end]))
    with pytest.raises(ValueError, match="손목"):
        check_plate_joint_path(names, np.radians([start, [280, 65, 100, 190, -10, 95]]))


def test_excessive_joint_path_is_stopped_between_moveit_plan_and_execution():
    from moveit_msgs.msg import RobotTrajectory
    from trajectory_msgs.msg import JointTrajectoryPoint

    from construct_robot.nodes.weld_runtime_node import WeldGuiNode

    trajectory = RobotTrajectory()
    trajectory.joint_trajectory.joint_names = [f"right_manipulator_joint{i}" for i in range(1, 7)]
    trajectory.joint_trajectory.points = [
        JointTrajectoryPoint(positions=np.radians(q).tolist())
        for q in ([280, 65, 100, 190, 30, 95], [280, 65, 100, 350, 30, 95], [280, 65, 100, 190, 30, 95])
    ]
    calls = []
    node = SimpleNamespace(move_group_client="plan", execute_trajectory_client="execute")
    node._check_plate_joint_plan = lambda step, path: WeldGuiNode._check_plate_joint_plan(node, step, path)

    def send(client, goal, label):
        calls.append(client)
        return SimpleNamespace(error_code=SimpleNamespace(val=1), planned_trajectory=trajectory)

    node._send_action_goal_and_wait = send
    ok, text = WeldGuiNode._plan_and_execute_joint_line(node, {"pose_label": "평판 WAIT", "plate_joint_path": True}, None)
    assert not ok and "이동량" in text and calls == ["plan"]


def test_plate_cartesian_executor_checks_the_planned_joints_before_motion():
    from construct_robot.nodes.cartesian_path_server import CartesianPathActionServer

    names = [f"right_manipulator_joint{i}" for i in range(1, 7)]
    points = [SimpleNamespace(positions=np.radians(q).tolist()) for q in
              ([280, 65, 100, 190, 30, 95], [280, 65, 100, 195, -15, 95])]
    path = SimpleNamespace(joint_names=names, points=points)
    response = SimpleNamespace(fraction=1.0, solution=SimpleNamespace(joint_trajectory=path))
    aborts = []
    server = SimpleNamespace(get_parameter=lambda _: SimpleNamespace(value=True),
                             plan_with_moveit=lambda *_a, **_kw: response,
                             _requested_start_state=lambda _: None, publish_weld_markers=lambda *_: None)
    request = SimpleNamespace(execute_requested=True, reuse_approved_plan=False, waypoints=[Pose()],
                              visualize_path=True)
    handle = SimpleNamespace(request=request, abort=lambda: aborts.append(True))
    result = CartesianPathActionServer._execute_callback(server, handle, plate_joint_path=True)
    assert not result.success and "손목" in result.message and aborts == [True]


def test_plate_panel_keeps_unprepared_motion_and_recipe_loading_disabled(tmp_path, monkeypatch):
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    from construct_robot.gui.plate_weld_panel import PlateWeldPanel
    monkeypatch.setenv("CONSTRUCT_PLATE_WELD_ROOT", str(tmp_path))
    host = SimpleNamespace(root=root, precision_sensing_test_panel=SimpleNamespace(scan_point_path=lambda x: tmp_path / x))
    try:
        panel = PlateWeldPanel(host, root)
        assert panel.run_button.instate(("disabled",))
        assert panel.load_button.instate(("disabled",))
        assert not panel.fit_button.instate(("!disabled",))
        panel.position.set("3G")
        panel.refresh()
        assert list(panel.pass_box["values"]) == ["1", "2", "3"]
    finally:
        root.destroy()
