from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from construct_robot.application import hbeam_scan_weld as weld
from construct_robot.application.hbeam_sensing import HBeamFiles, read_report
from construct_robot.application.hbeam_weld_reference import source_record
from construct_robot.application.pass_postures import POSTURE_STATES
from construct_robot.core.scan_reference import matrix_quat


def save_goal_reference(folder, station, wire, p1, j):
    path = folder / "hbeam_p2_goal_reference.yaml"
    poses = {key: {axis: state[axis] for axis in ("position_m", "orientation_xyzw")}
             for key, state in (("p1_reference_tcp_world", p1), ("j_tcp_world", j))}
    weld.atomic_yaml(path, dict(schema=weld.P2_GOAL_J_SCHEMA, joint="web", station=station,
                               wire_tcp_m=wire.tolist(), **poses))
    return path


@pytest.fixture
def session(tmp_path, monkeypatch):
    files = HBeamFiles(tmp_path, "web")
    rotation = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
    quat = matrix_quat(rotation).tolist()
    wire = np.array([0., 0., .020])
    monkeypatch.setattr(weld, "stickout_tip_tcp_m", lambda: wire)
    monkeypatch.setattr(weld, "teaching_config_dir", lambda: tmp_path)
    monkeypatch.setattr(weld, "task_config_directory", lambda position: tmp_path)
    weld.atomic_yaml(tmp_path / "hbeam_taught_grooves.yaml", {
        "schema": weld.TAUGHT_GROOVE_SCHEMA,
        "joints": {"web": {"root_centers_world_m": [[0., 0., 0.], [0., 0., .29]],
                          "plate_normal_world": [0., 1., 0.]}},
    })

    def posture(_, name):
        p2 = name == "hbeam_p2"
        file = tmp_path / f"{name}.yaml"
        file.touch()
        states = {}
        for state in POSTURE_STATES:
            a = .29 if state in ("weld_goal_wait", "weld_end") else 0.
            x = .003 if p2 else 0.
            tip = np.array([x, .002 if p2 else 0., a])
            if state.endswith("wait"):
                tip[1] += .025
            states[state] = {"group": "right_manipulator", "position_m": (tip - rotation @ wire).tolist(),
                             "orientation_xyzw": quat, "positions": (), "names": ()}
        return {"source": file, "states": states}

    monkeypatch.setattr(weld, "load_pass_posture_poses", posture)
    monkeypatch.setattr(weld, "posture_file", lambda position, name: posture(position, name)["source"])
    root, cap = (posture("3G", name)["states"]["weld_end"] for name in ("hbeam_p1", "hbeam_p2"))
    save_goal_reference(tmp_path, "E", wire, root, cap)
    programme = weld._save(tmp_path / "programme.json", {"arrival": {"pass_role": "root", "nozzle_to_point_mm": 32.}})
    spec = weld._save(tmp_path / "spec.json", {"scene": {"model": {"sha256": "hbeam"}}, "groove": {"thickness_mm": 8.},
                      "length_mm": 290., "rough": {"sigma_along_m": .003, "sigma_across_m": .003,
                                                  "sigma_normal_m": .003, "tilt_sigma_rad": .02}})
    scan_wire = np.eye(4)
    scan_wire[2, 3] = 18.

    def scan(name, shift=(0., 0., 0.), estimated=True, turn=None):
        run = files.work / "runs" / name
        request = {"stage": "pre_weld", "base_frame": "World", "tcp_frame": "tcp",
                   "captures": [name], "joint_spec": source_record(spec), "tcp_from_wire_mm": scan_wire.tolist(),
                   "source_programme": source_record(programme)}
        weld._save(run / "ends/request.json", request)
        robot = run / "robot/robot_description.urdf"
        robot.parent.mkdir(parents=True)
        robot.write_text('<robot name="test"><link name="World"/></robot>')
        result = {"run_dir": str(run), "joint": "web", "capture": {"status": "OK"}}
        if estimated:
            turn = np.eye(3) if turn is None else turn
            normal = turn[:, 1]
            across = turn[:, 0]
            pose = {key: np.eye(4) for key in ("start", "goal")}
            points = {"S": np.asarray(shift), "E": np.asarray(shift) + .29 * turn[:, 2]}
            for target, end in zip(pose.values(), points, strict=True):
                target[:3, :3] = turn @ rotation
                target[:3, 3] = 1000 * points[end] - 32 * target[:3, 2]
            estimate = {"status": "ENDS_ESTIMATED", "endpoints_ready": True, "request": request, "frame": "World",
                        "task_ends": {end: {"point_base_mm": (p * 1000).tolist()} for end, p in points.items()},
                        "passes": [{"pass_index": 1, "weld_direction": {"travel": "S->E"},
                                    **{f"{end}_tcp_pose_base_mm": matrix.tolist() for end, matrix in pose.items()}}]}
            weld._save(run / "ends/measured_joint.json",
                       {"joint_id": "web", "frame": "World", "centerline": {"n": normal.tolist()},
                        "section_planes": {"top": {"N": normal.tolist(), "c": normal @ shift + .008},
                                           "square": {"N": (-across).tolist(), "c": -across @ shift - .0025},
                                           "bevel": {"N": across.tolist(), "c": across @ shift - .0025}}})
            result["end_estimate"] = source_record(weld._save(run / "ends/end_estimate.json", estimate))
        return weld._save(run / "LAB_HBEAM_RESULT.json", result)

    reference = scan("before")
    weld.save_reference(files, reference)
    paths = weld.calibration_files(files, 1)
    paths.records.parent.mkdir(exist_ok=True)
    paths.records.write_text("end_a and end_b")
    C = np.eye(4)
    C[:3, 3] = [.001, .002, 0.]
    weld._save(paths.fit, {"schema": weld.FIT_SCHEMA, "joint": "web", "pass_index": 1,
                          "scan": source_record(reference), "posture": paths.posture_source,
                          "records": source_record(paths.records), "wire_tcp_m": wire.tolist(),
                          "base_from_scan": C.tolist()})
    return files, reference, scan, wire


def test_fresh_scan_moves_both_passes_with_one_touch_fit(session):
    files, reference, scan, wire = session
    shift = np.array([.013, -.009, .021])
    latest = scan("new", shift)
    path, report = weld.write_targets(files, latest, 1)
    expected = shift + [.001, .002, 0.]
    np.testing.assert_allclose((weld.tcp(report["states"]["weld_start"]) @ np.r_[wire, 1.])[:3], expected)
    wait = np.array(report["states"]["weld_start_wait"]["position_m"]) - report["states"]["weld_start"]["position_m"]
    np.testing.assert_allclose(wait, [0., .013, 0.], atol=1e-12)
    assert weld.load_targets(files, 1, capture=latest, for_weld=True)[0] == path
    with pytest.raises(ValueError, match="변경"):
        weld.load_targets(files, 1, capture=reference, for_weld=True)
    _, p2 = weld.write_targets(files, latest, 2)
    assert report["fit"] == p2["fit"] and report["pass_posture"] != p2["pass_posture"]
    tip2 = (weld.tcp(p2["states"]["weld_start"]) @ np.r_[wire, 1.])[:3]
    np.testing.assert_allclose(tip2, expected + [.003, .002, 0.])
    weld.calibration_files(files, 2).records.write_text("shared points edited")
    for number in (1, 2):
        with pytest.raises(ValueError, match="변경"):
            weld.load_targets(files, number)


def test_fresh_scan_accepts_workpiece_geometry_toggle_but_rejects_tcp_change(session):
    files, reference, scan, wire = session
    shift = np.array([.013, -.009, .021])
    latest = scan("new", shift)
    model = """<robot name="test">
      <link name="World"/>
      <link name="hongik_hbeam_link">{geometry}</link>
      <link name="tcp"/>
      <joint name="tcp_joint" type="fixed">
        <parent link="World"/><child link="tcp"/><origin xyz="0 0 {z}"/>
      </joint>
    </robot>"""
    geometry = '<geometry><box size="0.3 0.2 0.1"/></geometry>'
    old_robot = reference.parent / "robot/robot_description.urdf"
    new_robot = latest.parent / "robot/robot_description.urdf"
    old_robot.write_text(model.format(geometry=f"<visual>{geometry}</visual><collision>{geometry}</collision>", z=.03))
    new_robot.write_text(model.format(geometry="", z=.03))
    weld.save_reference(files, reference)

    path, target = weld.write_targets(files, latest, 1)
    tip = (weld.tcp(target["states"]["weld_start"]) @ np.r_[wire, 1.])[:3]
    np.testing.assert_allclose(tip, shift + [.001, .002, 0.])
    assert weld.load_targets(files, 1, capture=latest, for_weld=True)[0] == path
    assert source_record(new_robot) in target["sources"]

    new_robot.write_text(model.format(geometry="", z=.05))
    with pytest.raises(ValueError, match="로봇 모델"):
        weld.write_targets(files, latest, 1)


def test_saved_apply_presets_keep_the_selected_p1_and_j_after_a_new_scan(session, monkeypatch):
    from construct_robot.application import pass_postures

    files, reference, scan, _ = session
    original_posture_file = weld.posture_file
    monkeypatch.setattr(pass_postures, "task_config_directory", lambda position: files.session)
    monkeypatch.setattr(weld, "posture_file", lambda position, name: (
        pass_postures.posture_file(position, name) if name.startswith("hbeam_saved_")
        else original_posture_file(position, name)))
    p1_path, p1 = weld.write_targets(files, reference, 1)
    _, p2 = weld.write_p2_from_p1(files)
    latest = scan("new", shift=(.02, -.01, .006))
    weld.write_targets(files, latest, 1)

    paths = weld.save_apply_targets(files, reference)
    weld.invalidate_targets(files)
    for number, prior in enumerate((p1, p2), 1):
        path, saved = weld.load_saved_targets("3G", number)
        assert path == paths[number - 1]
        assert saved["p1_source"] == source_record(p1_path)
        assert "robot_start" not in saved["states"]
        for state in weld.POSTURE_STATES:
            np.testing.assert_allclose(weld.tcp(saved["states"][state]), weld.tcp(prior["states"][state]))


def test_preview_transfers_the_measured_j_on_the_correct_end_after_rotation(session, monkeypatch):
    files, _, scan, wire = session
    taught = weld.load_pass_posture_poses

    def posture(position, name):
        row = taught(position, name)
        root = name == "hbeam_p1"
        for end, (state, offset) in enumerate(zip(weld.NODES.values(), (.0008, .0014), strict=True)):
            pose = row["states"][state]
            if root:
                pose["position_m"][0] += offset
            else:
                pose["position_m"][2] = (.283 if end == 0 else .004)
                pose["orientation_xyzw"] = [0., 0., 0., 1.]
        return row

    monkeypatch.setattr(weld, "load_pass_posture_poses", posture)
    original = [posture("3G", f"hbeam_p{number}")["states"] for number in (1, 2)]
    # P2 runs from E to S. J is paired with the actual P1 START at S.
    j = dict(original[1]["weld_end"], position_m=[.004, .024, .009],
             orientation_xyzw=matrix_quat(np.array([[.8, -.6, 0.], [.6, .8, 0.], [0., 0., 1.]])).tolist())
    folder = weld.task_config_directory("3G")
    save_goal_reference(folder, "S", wire, original[0]["weld_start"], j)
    turn = np.array([[.8, -.6, 0.], [.6, .8, 0.], [0., 0., 1.]])
    shift = np.array([.019, -.011, .012])
    capture = scan("turned", shift, turn=turn)
    preview = weld.preview_pass_targets(files, capture)
    assert not any(weld.target_path(files, number).exists() for number in preview)
    tips = weld._wire_tips({end: weld.tcp(preview[1]["states"][state]) for end, state in weld.NODES.items()}, wire)
    for (end, tip), offset in zip(tips.items(), (.0008, .0014), strict=True):
        center = shift + turn @ [.001, .002, .29 if end == "goal" else 0.]
        np.testing.assert_allclose(tip, center + offset * turn[:, 0], atol=1e-12)
    for root, cap in zip(weld.NODES.values(), reversed(weld.NODES.values()), strict=True):
        basis_old = weld.tcp(original[0][root])
        cap_old = weld.tcp(j if cap == "weld_end" else original[1][cap])
        basis_new, cap_new = weld.tcp(preview[1]["states"][root]), weld.tcp(preview[2]["states"][cap])
        np.testing.assert_allclose(np.linalg.solve(basis_new, cap_new), np.linalg.solve(basis_old, cap_old), atol=1e-12)
    # The same physical weld end is required even when its logical P1 end is START.
    save_goal_reference(folder, "E", wire, original[0]["weld_start"], j)
    with pytest.raises(ValueError, match="진행 방향"):
        weld.preview_pass_targets(files, capture)


def test_saved_pre_weld_target_recalculates_legacy_layout_without_editing_capture(session):
    files, reference, _, _ = session
    path, expected = weld.write_targets(files, reference, 1)
    previous = dict(expected, states={})
    previous.pop("taught_groove")
    weld._save(path, previous)
    weld._save(weld.target_path(files, 1), source_record(path))
    saved = path.read_bytes()

    assert weld.load_targets(files, 1, capture=reference, for_weld=True) == (path, expected)
    assert path.read_bytes() == saved


def test_p2_from_p1_uses_the_latest_saved_pose_and_does_not_publish_a_weld_receipt(session):
    files, first_capture, scan, _ = session
    weld.write_targets(files, first_capture, 1)
    first, _ = weld.write_p2_from_p1(files)
    before = first.read_bytes()
    latest = scan("latest_p1", [.013, -.009, .021])
    root_path, p1 = weld.write_targets(files, latest, 1)
    corrected_start = p1["states"]["weld_start"]["position_m"]
    corrected_start[0] += .001
    weld._save(root_path, p1)
    weld._save(weld.target_path(files, 1), source_record(root_path))

    path, p2 = weld.write_p2_from_p1(files)
    assert path == latest.parent / "weld_pass_2_from_p1.json"
    assert p2["root_target"] == source_record(root_path) and p2["scan"] == source_record(latest)
    assert read_report(path) == p2
    assert first.read_bytes() == before
    for end in weld.NODES:
        root = weld.tcp(p1["states"][weld.NODES[end]])
        cap = weld.tcp(p2["states"][weld.NODES[end]])
        wait = weld.tcp(p2["states"][weld.WAIT_NODES[end]])
        np.testing.assert_allclose(cap[:3, 3] - root[:3, 3], [.003, .002, 0.], atol=1e-12)
        np.testing.assert_allclose(wait[:3, 3] - cap[:3, 3], [0., .025, 0.], atol=1e-12)
    assert not weld.target_path(files, 2).exists()
    with pytest.raises(ValueError, match="P2의 왕복 스캔"):
        weld.load_targets(files, 2, for_weld=True)


@pytest.mark.parametrize("has_normal_approach", (False, True))
def test_saved_3g_target_rebuilds_axial_waits_from_the_scan_in_memory(session, has_normal_approach):
    files, reference, _, wire = session
    path, saved = weld.write_targets(files, reference, 1)
    if has_normal_approach:
        saved["web_root_approach"].pop("axis")
    else:
        saved.pop("web_root_approach")
    for end, (c, s) in zip(weld.NODES, ((.8, .6), (.6, .8)), strict=True):
        state = saved["states"][weld.NODES[end]]
        tip = (weld.tcp(state) @ np.r_[wire, 1.])[:3]
        rotation = np.array([[c, 0., s], [s, 0., -c], [0., 1., 0.]])
        state.update(position_m=(tip - rotation @ wire).tolist(), orientation_xyzw=matrix_quat(rotation).tolist())
        saved["states"][weld.WAIT_NODES[end]]["position_m"] = np.add(state["position_m"], [0., .013, 0.]).tolist()
    weld._save(path, saved)
    weld._save(weld.target_path(files, 1), source_record(path))
    saved_bytes = path.read_bytes()

    _, recovered = weld.load_targets(files, 1, for_weld=True)
    assert path.read_bytes() == saved_bytes
    assert recovered["web_root_approach"]["axis"] == "wire"
    for end, across in (("start", -.00975), ("goal", -.013 * 4 / 3)):
        wait, target = weld.entry_motion(recovered, end)["points"]
        np.testing.assert_allclose([getattr(wait.position, a) - getattr(target.position, a) for a in "xyz"],
                                   [across, .013, 0.], atol=1e-12)
        assert target == weld._state_pose(saved["states"][weld.NODES[end]])
        assert wait.orientation == target.orientation


def test_web_approach_check_uses_measured_opening_and_keeps_the_weld_targets(session):
    files, reference, _, wire = session
    path, original = weld.write_targets(files, reference, 1)
    receipt = weld.target_path(files, 1)
    saved = path.read_bytes(), receipt.read_bytes()
    torch = np.array([[.8, 0., .6], [.6, 0., -.8], [0., 1., 0.]])
    aims = {}
    for end, key in weld.NODES.items():
        state = original["states"][key]
        tip = (weld.tcp(state) @ np.r_[wire, 1.])[:3]
        aims[end] = tip
        state.update(position_m=(tip - torch @ wire).tolist(), orientation_xyzw=matrix_quat(torch).tolist())

    candidate = weld.web_approach_check_target(files, original)
    assert (path.read_bytes(), receipt.read_bytes()) == saved
    for end, key in weld.NODES.items():
        source, check, wait = (weld.tcp(row) for row in (original["states"][key], candidate["states"][key],
                                                       candidate["states"][weld.WAIT_NODES[end]]))
        tip = (check @ np.r_[wire, 1.])[:3]
        np.testing.assert_allclose((source @ np.r_[wire, 1.])[:3], aims[end])
        np.testing.assert_allclose(tip - aims[end], [.0009, .004, 0.], atol=1e-10)
        assert weld._attitude_error(source[:3, :3], check[:3, :3]) == pytest.approx(7.)
        np.testing.assert_allclose(check[:3, :3], wait[:3, :3])
        np.testing.assert_allclose(weld.unit(check[:3, 3] - wait[:3, 3]), check[:3, 2], atol=1e-10)
        assert (wait @ np.r_[wire, 1.])[1] == pytest.approx(.015)


def test_different_goal_attitude_uses_p1_fit_for_targets(session, monkeypatch):
    files, reference, _, _ = session
    load = weld.load_pass_posture_poses

    def posture(position, name):
        result = load(position, name)
        if name == "hbeam_p2":
            end = result["states"]["weld_end"]
            end["orientation_xyzw"] = [0., 0., 0., 1.]
        return result

    monkeypatch.setattr(weld, "load_pass_posture_poses", posture)
    first, fit = weld.load_fit(files, 1)
    second = weld.calibration_files(files, 2)
    assert second.calibration_pass == 2
    assert second.records != first.records
    with pytest.raises(ValueError, match="P2 용접자세"):
        weld.load_fit(files, 2)
    weld.check_scan_inputs(files, 2)
    for number in (1, 2):
        weld.write_targets(files, reference, number)
    assert weld.load_targets(files, 2)[1]["fit"] == source_record(first.fit)
    second.records.write_text("independent touches")
    weld._save(second.fit, dict(fit, pass_index=2, posture=second.posture_source, records=source_record(second.records)))
    weld.invalidate_calibrated_targets(files, second)
    assert weld.load_targets(files, 2)[1]["fit"] == weld.load_targets(files, 1)[1]["fit"]


def test_post_root_estimator_supplies_p2_and_wire_conversion_is_applied_once(session):
    files, reference, scan, wire = session
    root, cap = (weld.load_pass_posture_poses("3G", name)["states"]["weld_end"]
                 for name in ("hbeam_p1", "hbeam_p2"))
    j = dict(cap, position_m=np.subtract(cap["position_m"], [0., 0., .006]).tolist())
    folder = weld.task_config_directory("3G")
    goal_reference = save_goal_reference(folder, "E", wire, root, j)
    weld.write_targets(files, reference, 2)
    with pytest.raises(ValueError, match="P1 용접 후"):
        weld.load_targets(files, 2, for_weld=True)
    with pytest.raises(ValueError, match="P1의 왕복 스캔"):
        weld.check_scan_inputs(files, 2, require_saved_p1=True)
    turn = np.array([[.8, -.6, 0.], [.6, .8, 0.], [0., 0., 1.]])
    root_capture = scan("active_p1", [.013, -.009, .021], turn=turn)
    root_path, root_targets = weld.write_targets(files, root_capture, 1)
    root_targets["states"]["weld_end"]["position_m"][0] += .001
    weld._save(root_path, root_targets)
    weld._save(weld.target_path(files, 1), source_record(root_path))
    weld.check_scan_inputs(files, 2, require_saved_p1=True)
    p2_preview, predicted = weld.write_p2_from_p1(files)
    latest = scan("after", estimated=False)
    weld.prepare_p2_estimate(files, latest)
    request = read_report(latest.parent / "ends/request.json")
    assert request["stage"] == "post_weld" and request["completed_pass_index"] == 1
    assert request["rescan_surface_options"]["mode"] == "filled_cap"
    programme = Path(request["previous"])
    baseline = read_report(programme)
    assert baseline["request"]["captures"] == ["active_p1"] and request["captures"] == ["after"]
    registration = np.eye(4)
    registration[:3, :3] = [[.96, -.28, 0.], [.28, .96, 0.], [0., 0., 1.]]
    registration[:3, 3] = [.002, -.003, .001]
    registration_mm = registration.copy()
    registration_mm[:3, 3] *= 1000
    normal = registration[:3, :3] @ turn[:, 1]
    measured = read_report(root_capture.parent / "ends/measured_joint.json")
    measured["centerline"]["n"] = normal.tolist()
    weld._save(latest.parent / "ends/measured_joint.json", measured)
    row = baseline["passes"][1]
    # Inject the estimator's registered TCPs after a 2 mm rise.
    for key in ("start_tcp_pose_base_mm", "goal_tcp_pose_base_mm"):
        pose = registration_mm @ np.asarray(row[key])
        pose[:3, 3] += 2. * normal
        row[key] = pose.tolist()
    report = read_report(root_capture.parent / "ends/end_estimate.json")
    report.update(request=request, rescan_registration={"D_base_mm": registration_mm.tolist()},
                  rescan_correction={"applied": True, "reference_estimate": source_record(programme)}, passes=[row])
    current = read_report(latest)
    current["end_estimate"] = source_record(weld._save(latest.parent / "ends/end_estimate.json", report))
    weld._save(latest, current)
    with pytest.raises(ValueError, match="채워진 비드"):
        weld.write_targets(files, latest, 2)
    row["rescan_correction"] = {"ends": {end: {"method": "filled_cap", "lateral_shift_m": 0.}
                                        for end in ("start", "goal")}}
    current["end_estimate"] = source_record(weld._save(latest.parent / "ends/end_estimate.json", report))
    weld._save(latest, current)
    path, targets = weld.write_targets(files, latest, 2)
    assert weld.load_targets(files, 2, capture=latest, for_weld=True)[0] == path
    assert targets["p2_goal_reference"] == source_record(goal_reference)
    assert p2_preview != path and targets["p1_target"] == source_record(root_path)
    for node in weld.NODES.values():
        expected = registration @ weld.tcp(predicted["states"][node])
        expected[:3, 3] += .002 * normal
        np.testing.assert_allclose(weld.tcp(targets["states"][node]), expected, atol=1e-12)
    entry = weld.entry_motion(targets, "start")
    assert len(entry["points"]) == 2
    np.testing.assert_allclose(
        np.subtract(targets["states"]["weld_start_wait"]["position_m"], targets["states"]["weld_start"]["position_m"]),
        .005 * normal, atol=1e-12)
    weld.write_targets(files, reference, 1)
    with pytest.raises(ValueError, match="최신 P1"):
        weld.load_targets(files, 2, for_weld=True)
    save_goal_reference(folder, "E", wire, root, cap)
    with pytest.raises(ValueError, match="J 끝점 기준"):
        weld.load_targets(files, 2, for_weld=True)


def test_fast_touch_record_checks_the_model_and_saves_a_named_snapshot(session):
    import yaml

    files, reference, _, _ = session
    path = weld.calibration_files(files, 1).records
    path.unlink()
    names = [f"right_manipulator_joint{i}" for i in range(6, 0, -1)]
    robot = (reference.parent / "robot/robot_description.urdf").read_text()
    weld_pose = weld.tcp(weld.weld_attitude(weld.calibration_files(files, 1), "end_a"))
    with pytest.raises(ValueError, match="로봇 모델"):
        weld.save_touch_sample(files, 1, "end_a", names, [0.] * 6, weld_pose, robot + " ")
    with pytest.raises(ValueError, match="토치 각도가 90.00°"):
        weld.save_touch_sample(files, 1, "end_a", names, [0.] * 6, np.eye(4), robot)
    assert not path.exists()
    q = np.arange(6) * .1
    weld.save_touch_sample(files, 1, "end_a", names, q, weld_pose, robot)
    recorded = yaml.safe_load(path.read_text())
    assert recorded["records"][0]["label"] == "end_a"
    np.testing.assert_allclose(recorded["records"][0]["joints_deg"], np.degrees(q[::-1]))
    np.testing.assert_allclose(recorded["records"][0]["T_base_tcp"], weld_pose)


def test_both_pass_touches_keep_the_measured_timestamp(session):
    from datetime import datetime

    import yaml

    files, reference, _, _ = session
    paths = weld.calibration_files(files, 2)
    paths.records.unlink()
    names = tuple(f"right_manipulator_joint{i}" for i in range(1, 7))
    stamp = 1795694744.
    robot = (reference.parent / "robot/robot_description.urdf").read_text()
    poses = {label: weld.tcp(weld.weld_attitude(paths, label)) for label in weld.TOUCH_LABELS}
    for label, pose in poses.items():
        weld.save_touch_sample(files, 2, label, names, [0.] * 6, pose, robot, captured_at=datetime.fromtimestamp(stamp))
    touches = weld.touch_wire_points_world(files, paths)
    assert touches.keys() == set(weld.TOUCH_LABELS)
    for label, pose in poses.items():
        np.testing.assert_allclose(touches[label], (pose @ np.r_[paths.wire, 1.])[:3])
    records = yaml.safe_load(paths.records.read_text())["records"]
    assert [row["label"] for row in records] == list(weld.TOUCH_LABELS)
    assert all(datetime.fromisoformat(row["time"]).timestamp() == stamp for row in records)


@pytest.mark.parametrize("end,wait", [("start", "START WAIT"), ("goal", "GOAL WAIT")])
@pytest.mark.parametrize("collision_checking", [True, False])
@pytest.mark.parametrize("opening_approach,fraction,approach_check", [
    (None, 1., False), ("root_approach", 1., False), ("web_root_approach", 1., False),
    ("web_root_approach", .6, False), ("web_root_approach", 1., True), ("web_root_approach", .6, True),
])
def test_endpoint_moves_via_initial_and_wait_and_stops_on_contact(
        session, end, wait, collision_checking, opening_approach, fraction, approach_check, monkeypatch):
    from construct_robot.application import scan_start_touch

    monkeypatch.setattr(scan_start_touch, "fresh_touch_state", lambda *_: False)
    monkeypatch.setattr(scan_start_touch, "touch_ready_error", lambda _: None)
    files, reference, _, _ = session
    _, target = weld.write_targets(files, reference, 1)
    if opening_approach != "web_root_approach":
        target.pop("web_root_approach")
    names = [f"right_manipulator_joint{i}" for i in range(1, 7)]
    target["states"][weld.WAIT_NODES[end]].update(names=names, positions=[.2] * 6)
    wait_pose = weld._state_pose(target["states"][weld.WAIT_NODES[end]])
    initial = ("right_manipulator", names, [.1] * 6, wait_pose)
    contact = weld._state_pose(target["states"][weld.NODES[end]])
    if opening_approach == "web_root_approach":
        contact.position.y += .003
    else:
        contact.position.z += .003
    if opening_approach == "root_approach":
        target["states"][weld.WAIT_NODES[end]]["position_m"][2] += .010
        wait_pose = weld._state_pose(target["states"][weld.WAIT_NODES[end]])
        target.update(joint="top_flange", root_approach={"speed_m_s": .002}, normal_world=[0., 0., 1.])
    calls, outputs = [], []
    enabled = not bool(opening_approach)

    def check_policy(step):
        assert step.get("hbeam_endpoint_no_collision", False) == (not collision_checking and not opening_approach)

    def plan(step, start, _check):
        check_policy(step)
        calls.append((step["pose_label"], False, None))
        assert list(start.values()) == pytest.approx([0. if step["pose_label"] != wait else .1] * 6)
        return SimpleNamespace(joint_trajectory=SimpleNamespace(
            joint_names=names, points=[SimpleNamespace(positions=step["positions"])]))

    def cartesian(step, execute):
        if execute:
            assert enabled
        check_policy(step)
        assert step.get("tcp_speed_m_s", 0.) == (.002 if opening_approach else 0.)
        assert step.get("capture_touch_joint_edge", False) == bool(opening_approach)
        if opening_approach:
            entry = weld.entry_motion(target, end)["points"]
            assert step["points"] == ((*entry, entry[0]) if approach_check else entry)
        if approach_check:
            assert step["waypoint_hold_s"] == (0., 3., 0.)
            assert step["interpolation_step"] == .00025
        calls.append(("Cartesian", execute, step["touch_guard"]))
        return (False, "stopped by Fastech DI0") if execute and not approach_check else (True, "checked")

    def resolve_wait(step, _initial):
        check_policy(step)
        return step["positions"]

    def move_named(step, execute):
        assert execute and enabled
        calls.append((step["pose_label"], execute, step["touch_guard"]))
        return True, "ok"

    node = SimpleNamespace(node_touch_input_states={"right": False},
                           capture_measured_teaching_snapshot=lambda *_: (names, [0.] * 6, wait_pose, {}),
                           check_state_validity=lambda *_, **__: (True, [], ""),
                           resolve_hbeam_wait=resolve_wait,
                           plan_hbeam_joint_transfer=plan, _fk_pose_for_joints=lambda *_: wait_pose,
                           hbeam_approach_fraction=lambda *_: fraction,
                           require_hbeam_plan_start=lambda *_: None,
                           touch_guard_edge_pose=contact,
                           run_sequence_named_pose=move_named,
                           run_sequence_cartesian_motion=cartesian)
    def set_output(channel, value):
        nonlocal enabled
        assert channel == 0
        assert calls[-1][0] == "Cartesian" and calls[-1][1] is not value
        enabled = value
        outputs.append(value)
        return True, "readback verified"

    host = SimpleNamespace(node=node, fastech_previous_state=SimpleNamespace(connected=True, digital_out=[enabled]),
                           _set_fastech_output_sync=set_output)
    kwargs = dict(check=lambda: None, progress=lambda _: None, collision_checking=collision_checking,
                  approach_check=approach_check)
    if approach_check and fraction == 1.:
        result = weld.move_endpoint(host, target, end, initial, .2, **kwargs)
        assert "3초 정지 후 대기점 복귀 완료" in result
    else:
        failure = (f"{end.upper()} 정위치 진입 차단" if fraction < 1. else "stopped by Fastech DI0")
        with pytest.raises(RuntimeError, match=failure) as error:
            weld.move_endpoint(host, target, end, initial, .2, **kwargs)
    if fraction < 1.:
        assert "목표 전 5.20 mm" in str(error.value)
        assert [row[0] for row in calls][1:] == [wait]
        assert not any(row[1] for row in calls)
        assert outputs == []
        return
    if opening_approach and not approach_check:
        assert "단면 법선 +3.00 mm" in str(error.value)
    assert [row[0] for row in calls][1:] == [wait, "Cartesian", calls[0][0], wait, "Cartesian"]
    assert [row[1] for row in calls] == [False, False, False, True, True, True]
    assert all(row[2] for row in calls[2:])
    assert outputs == ([True, False] if opening_approach else [])


def test_endpoint_output_is_restored_when_fresh_contact_feedback_is_missing(monkeypatch):
    from unittest.mock import Mock, call
    from construct_robot.application import scan_start_touch

    monkeypatch.setattr(scan_start_touch, "fresh_touch_state", lambda *_: None)
    monkeypatch.setattr(scan_start_touch, "touch_ready_error", lambda _: None)
    host = SimpleNamespace(node=object(), fastech_previous_state=SimpleNamespace(connected=True, digital_out=[False]),
                           _set_fastech_output_sync=Mock(return_value=(True, "readback verified")))
    with pytest.raises(RuntimeError, match="Fastech 접촉 OFF"):
        with weld.endpoint_touch_enable(host, lambda: None):
            pytest.fail("No move can start without fresh Fastech feedback")
    assert host._set_fastech_output_sync.call_args_list == [call(0, True), call(0, False)]


@pytest.mark.parametrize("approach,pivot", [
    ("root_approach", False), ("root_approach", True), ("web_root_approach", False), ("cap_approach", False),
])
def test_scan_weld_entry_uses_the_endpoint_route_and_reverses_it_after_arc(approach, pivot):
    from construct_robot.application.scan_start_touch import START_TOUCH, configure_start_touch
    from construct_robot.application.weld_sequence_builder import build_weld_scenario, resolve_weld_endpoints
    from construct_robot.core.sequence_model import validate_managed_weld_sequence
    from test_weld_sequence_builder import MOTION, scenario, teaching

    poses = teaching()
    for name in weld.WAIT_NODES.values():
        poses[name][3].position.y -= .001
    states = {
        name: dict(group="right_manipulator",
                   position_m=[getattr(p.position, axis) for axis in "xyz"],
                   orientation_xyzw=[getattr(p.orientation, axis) for axis in "xyzw"])
        for name, (_, _, _, p) in poses.items()
    }
    target = {approach: {"speed_m_s": .002}, "states": states}
    if pivot:
        target["wire_tcp_m"] = [0., 0., .020]
        target[approach]["sections_world_m"] = [
            [[x, .240, .110], [x, .247, .100], [x, .252, .100], [x, .252, .110]]
            for x in (.50, .70)
        ]
    inputs = scenario(approach_mode="taught_wait", weave_enabled=approach == "cap_approach",
                      settings={"custom_hot_start_enabled": pivot},
                      weave_transverse_vector=(0., 1., 0.), goal_wait=poses["weld_goal_wait"],
                      endpoints=resolve_weld_endpoints(poses, start_is_sensed=False, goal_is_sensed=False,
                                                       sensed_endpoints={}))
    rows = build_weld_scenario(inputs, MOTION).steps
    configure_start_touch(rows, START_TOUCH)
    if approach == "web_root_approach":
        next(step for step in rows if step["weld_scenario_stage"] == "start_wait")["tcp_pose"] = poses["weld_start"][3]
    built = weld.configure_weld_entry(rows, target)
    assert validate_managed_weld_sequence(built, require_complete=True)
    stages = {step["weld_scenario_stage"]: step for step in built}
    assert "start_safe" not in stages
    contact = stages["start_contact"]
    assert contact["points"] == weld.entry_motion(target, "start")["points"]
    assert contact["hbeam_scan_entry"] and contact["collision_checking"] and contact["touch_guard"]
    if approach == "root_approach":
        wait, aligned, goal = contact["points"]
        assert aligned.position.z == wait.position.z
        assert aligned.position.x == goal.position.x
        assert aligned.orientation == wait.orientation == goal.orientation
    if approach == "web_root_approach":
        wait, goal = contact["points"]
        assert stages["start_wait"]["tcp_pose"] == wait
        assert stages["start_wait"]["resolve_target_tcp_ik"]
        assert wait.orientation == goal.orientation
    if pivot:
        from construct_robot.core.cartesian_path_common import quaternion_angular_distance
        from construct_robot.core.scan_reference import aim_from_tcp

        motion = stages["weld_motion"]
        nominal = contact["start_touch_nominal"]
        assert contact["points"][-1].position.z - nominal.position.z == pytest.approx(.0005)
        assert stages["start_wait"]["tcp_pose"] == wait
        assert stages["start_wait"]["resolve_target_tcp_ik"]
        assert stages["custom_hot_start"]["expected_start_tcp"] == nominal
        assert motion["points"][0].position.x == pytest.approx(nominal.position.x)
        assert quaternion_angular_distance(motion["points"][0].orientation, nominal.orientation) == pytest.approx(0.)
        taught_start, taught_end = (poses[name][3] for name in weld.NODES.values())
        angles = [quaternion_angular_distance(p.orientation, taught_start.orientation) for p in motion["points"]]
        assert np.degrees(angles[0]) == pytest.approx(3.75)
        assert np.degrees(max(angles)) == pytest.approx(5.5)
        assert quaternion_angular_distance(motion["points"][-1].orientation, taught_end.orientation) == pytest.approx(0.)
        tip = lambda p: aim_from_tcp([getattr(p.position, a) for a in "xyz"],
                                     [getattr(p.orientation, a) for a in "xyzw"], target["wire_tcp_m"])
        tips = np.stack([tip(p) for p in motion["points"]])
        np.testing.assert_allclose(tips[[0, -1]], [tip(taught_start), tip(taught_end)], atol=1e-12)
        np.testing.assert_allclose(tips[:, 1:], np.broadcast_to(tips[0, 1:], tips[:, 1:].shape), atol=1e-12)
    assert stages["goal_wait"]["points"] == tuple(reversed(weld.entry_motion(target, "goal")["points"][:-1]))


def test_unreachable_endpoint_is_reported_before_initial_motion(session):
    files, reference, _, _ = session
    _, target = weld.write_targets(files, reference, 1)
    names = [f"right_manipulator_joint{i}" for i in range(1, 7)]
    pose = weld._state_pose(target["states"]["weld_start"])
    initial = ("right_manipulator", names, [.1] * 6, pose)
    from unittest.mock import Mock
    node = SimpleNamespace(node_touch_input_states={"right": False},
                           capture_measured_teaching_snapshot=lambda *_: (names, [0.] * 6, pose, {}),
                           resolve_hbeam_wait=Mock(side_effect=RuntimeError("START WAIT 충돌")),
                           run_sequence_named_pose=Mock(), run_sequence_cartesian_motion=Mock())
    with pytest.raises(RuntimeError, match="충돌"):
        weld.move_endpoint(SimpleNamespace(node=node), target, "start", initial, .2,
                           check=lambda: None, progress=lambda _: None)
    node.run_sequence_named_pose.assert_not_called()
    node.run_sequence_cartesian_motion.assert_not_called()


def test_web_approach_check_refuses_an_initial_collision(session):
    from unittest.mock import Mock

    files, reference, _, _ = session
    _, target = weld.write_targets(files, reference, 1)
    names = [f"right_manipulator_joint{i}" for i in range(1, 7)]
    pose = weld._state_pose(target["states"]["weld_start"])
    node = SimpleNamespace(node_touch_input_states={"right": False},
                           capture_measured_teaching_snapshot=lambda *_: (names, [0.] * 6, pose, {}),
                           check_state_validity=lambda *_, **__: (False, ["torch / specimen"], ""),
                           plan_hbeam_joint_transfer=Mock(), run_sequence_named_pose=Mock())
    with pytest.raises(RuntimeError, match="현재 자세 MoveIt 충돌 · torch / specimen"):
        weld.move_endpoint(SimpleNamespace(node=node), target, "start", None, .2,
                           check=lambda: None, progress=lambda _: None, approach_check=True)
    node.plan_hbeam_joint_transfer.assert_not_called()
    node.run_sequence_named_pose.assert_not_called()
