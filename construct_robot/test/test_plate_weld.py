import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from geometry_msgs.msg import Pose

from construct_robot.application import plate_weld
from construct_robot.core.scan_reference import SeamFrame, quat_matrix
from construct_robot.io.teaching_yaml import atomic_yaml


@pytest.fixture(autouse=True)
def _connection_tab_wire_18mm(monkeypatch):
    """The plate wire follows the Connection tab; the tests run at the 18 mm the plate references were recorded with."""
    from construct_robot.application import tcp_calibration
    monkeypatch.setattr(plate_weld, "stickout_mm", lambda *_: 18.0)
    monkeypatch.setattr(plate_weld, "stickout_tip_tcp_m",
                        lambda *_: np.asarray(tcp_calibration.DEFAULT_WIRE_DIRECTION_TCP, float) * .018)


def test_plate_wire_follows_connection_tab(monkeypatch):
    monkeypatch.setattr(plate_weld, "stickout_tip_tcp_m", lambda *_: np.array([0., 0., .02]))
    assert plate_weld.touch_wire().tolist() == [0., 0., .02]


def test_bare_plate_design_stays_on_the_shoulders_when_the_fitted_root_is_skewed():
    from construct_robot.application.plate_preview_geometry import plate_section_registration

    normal = np.array([0., -.1, 1.])
    normal /= np.linalg.norm(normal)
    travel = np.array([1., 0., 0.])
    bevel = np.cross(normal, travel)
    lip = np.array([.02, -.15, .54])
    top = {"square_top_m": [lip, lip + .375 * travel], "normal_world": normal}
    # The independent bottom estimate has a lateral shift, a depth error and a skew.
    bottom = np.array([lip - .012 * normal + .002 * bevel, lip + .38 * travel + .004 * bevel])
    data = {"frame": SeamFrame.from_estimate(bottom[1] - bottom[0], [0., 0., 1.]), "specimen": {},
            "bevel_sign_w": 1, "weld_direction": "S->E", "ends": bottom + .007 * bevel,
            "square_ends": bottom, "root_gap_mm": 7., "taught_length_m": .380, "top_section": top}
    section = plate_section_registration(data)
    np.testing.assert_allclose(section.scan_axes, np.column_stack((travel, bevel, normal)), atol=1e-12)
    for station in (.0006, .3794):
        at_lip, at_root = section.world([[station, 0., .010], [station, .005, 0.]])
        np.testing.assert_allclose(at_lip, lip + station * travel, atol=1e-12)
        np.testing.assert_allclose(at_root - at_lip, .005 * bevel - .010 * normal, atol=1e-12)


@pytest.mark.parametrize("position, root_mode, length, square_only", [
    ("1G", None, .200, False), ("1G", None, .380, False),
    ("3G", "wall_nominal", .380, False), ("3G", "bevel_corner", .200, False),
    ("1G", None, .200, True), ("1G", None, .380, True), ("3G", "wall_nominal", .380, True),
])
def test_upper_corners_register_a_moved_specimen_and_every_pass_once(
        tmp_path, monkeypatch, position, root_mode, length, square_only):
    from construct_robot.application.plate_preview_geometry import plate_section_registration, plate_view_registration
    from construct_robot.application.scan_start_touch import configure_start_touch, start_touch_policy
    from construct_robot.core.scan_reference import PlateTouchTransform, aim_from_tcp, tcp_from_aim

    fp = plate_weld.scan_four_pass
    # This test isolates rigid registration and posture transfer. Supply a measured
    # feature at the nominal target so the synthetic scans need no surface cloud.
    from construct_robot.application import kiro_estimate as ke

    def measured_feature(est, points, initial, end, number, aim, from_design_end=False):
        origin, _, w, n, _, _ = ke._groove_end_frame(est, end)
        across, height = (aim - origin) @ np.c_[w, n] * 1000.
        if number == 2:
            return {"feature_world_m": aim.tolist(), "toe_height_mm": float(height),
                    "toe_across_mm": 0., "wall_lip_mm": 0.}
        return {"feature_world_m": aim.tolist(), "centre_across_mm": float(across),
                "square_edge_mm": float(across - 5.), "bevel_edge_mm": float(across + 5.)}

    monkeypatch.setattr(ke, "plate_rescan_end_feature", measured_feature)
    if root_mode is not None:
        monkeypatch.setattr(fp, "root_aim_mode_3g", lambda: root_mode)
    normal = np.array([0., 0., 1.] if position == "1G" else [0., 1., 0.])
    scan_axis = np.array([0., -1., 0.] if position == "1G" else [0., 0., -1.])
    direction = "S->E" if position == "1G" else "E->S"
    centre = np.array([-.13, -1.38, .56])
    wire = plate_weld.touch_wire()
    names = [f"right_manipulator_joint{i}" for i in range(1, 7)]
    recipe = {k: {"order": k} for k in plate_weld.passes_for(position)}

    def rotate(axis, degrees):
        radians = np.radians(degrees) / 2.
        return quat_matrix([*(np.eye(3)[axis] * np.sin(radians)), np.cos(radians)])

    def make_scan(label, place, yaw_deg, measured_gap=.005, root_height=0.):
        yaw = rotate(2, yaw_deg)
        frame = SeamFrame.from_estimate(yaw @ scan_axis, yaw @ normal)
        bevel_sign = int(np.sign(frame.w[0]))
        bevel = bevel_sign * frame.w
        square = {key: place + station * frame.u for key, station in (("S", -length / 2), ("E", length / 2))}
        root = {key: point + measured_gap * bevel + root_height * frame.n for key, point in square.items()}
        landmarks = {side: {key: (point + .01 * frame.n + shift * bevel).tolist() for key, point in square.items()}
                     for side, shift in (("square_top", 0.), ("bevel_top", .0108))}
        scan = tmp_path / label
        output = scan / "hongik_estimate"
        output.mkdir(parents=True)
        estimate = {"estimator": "kiro", "u": frame.u.tolist(), "n_plate": frame.n.tolist(),
                    "bevel_sign_w": bevel_sign, "weld_direction": direction,
                    "ends": {key: {"point_m": point.tolist()} for key, point in root.items()},
                    "corner2": {key: point.tolist() for key, point in square.items()},
                    "groove": {"depth_mm": 10. - root_height * 1e3, "root_gap_mm": measured_gap * 1e3, "opening_mm": 10.8,
                               "length_mm": length * 1e3, "opening_landmarks_world_m": landmarks},
                    "specimen": {"weld_length_mm": length * 1e3, "thickness_mm": 10., "root_gap_mm": 5.}}
        (output / "estimate.json").write_text(json.dumps(estimate))
        (scan / "scan.json").write_text(json.dumps({f"scan_{end}_tcp": {"position_m": point.tolist()}
                                        for end, point in zip(("start", "end"), square.values(), strict=True)}))
        weld_order = ("S", "E") if direction == "S->E" else ("E", "S")
        for k in fp.PASSES:
            aims = {end: root[key].tolist() for end, key in zip(plate_weld.ENDS, weld_order, strict=True)}
            atomic_yaml(output / "kiro" / f"pass_{k}.yaml", {"pass": k, **{
                f"current_{end}": fp._pose_doc(np.asarray(aim) + .018 * normal, [0., 0., 0., 1.])
                for end, aim in aims.items()}})
            atomic_yaml(output / "kiro" / f"pass_{k}_info.yaml", {"tcp_to_aim_point_mm": 18., "aim_point_World_m": aims})
        return scan

    scans = {
        "reference_initial": make_scan("reference_initial", centre, 0.),
        "reference_correction": make_scan("reference_correction", centre, 0.),
        "initial": make_scan("initial", centre + [.04, .03, .01], 16.),
        "correction": make_scan("correction", centre + [.04, .027, .011], 17., measured_gap=.0061, root_height=.0004),
        "after_p1_initial": make_scan("after_p1_initial", centre + [.061, .017, .02], -13.),
        "after_p1_correction": make_scan("after_p1_correction", centre + [.062, .015, .02], -12.,
                                         measured_gap=.0078, root_height=.001),
    }
    route = [tmp_path / f"scan_{end}.yaml" for end in "CD"]
    travel = length / 2 + .030
    for path, station in zip(route, (-travel, travel), strict=True):
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = centre + station * scan_axis + .38 * normal
        pose.orientation.w = 1.
        plate_weld.save_initial_state_yaml(path, plate_weld.GROUP, names, [.15] * 6, pose)
    calib = tmp_path / "calib.yaml"
    calib.write_text("{}")
    calls = []
    captured_routes = {}

    def capture(stage, waypoints, use_ik):
        calls.append(stage)
        assert all(path.is_file() for path in waypoints)
        captured_routes[stage] = waypoints
        return scans[stage]

    monkeypatch.setattr(plate_weld, "reference_route_alignment", lambda *_: (np.eye(3), np.zeros(3)))
    reference_dir = tmp_path / "new_reference"
    reference_dir.mkdir()
    reference_path = plate_weld.run_reference(reference_dir, route, calib, position, direction, capture,
                                               check_cancel=lambda: None, bevel_direction="+X")
    reference, geometry = plate_weld.validate_reference(reference_path, calib, position)
    rotation = rotate(2, 2.) @ rotate(1, -3.) if square_only else rotate(0, 4.) @ rotate(1, -3.) @ rotate(2, 2.)
    local = PlateTouchTransform(rotation, np.array([.012, -.006, .008]))
    known = local.in_world(geometry["frame"], geometry["ends"].mean(axis=0))

    def touch(landmark, end, point, ref=reference_path):
        pose = Pose()
        q = plate_weld.matrix_quat(rotate(0, 7. if end == "start" else -9.))
        pose.position.x, pose.position.y, pose.position.z = tcp_from_aim(point, q, wire)
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = q
        plate_weld.record_touch(ref, end, pose, landmark=landmark, four_corners=True)

    true_corners = known.apply(plate_weld.opening_corners(reference))
    landmarks = plate_weld.SQUARE_CORNERS if square_only else plate_weld.FOUR_CORNERS
    pending = list(zip(landmarks, true_corners[:len(landmarks)], strict=True))
    for (landmark, end), point in pending[:-1]:
        touch(landmark, end, point)
    with pytest.raises(ValueError, match="양끝" if square_only else "네 꼭짓점"):
        plate_weld.fit_upper_corners(reference_path, reference, geometry, square_only=square_only)
    with pytest.raises(ValueError, match="수직벽 2점 보정"):
        plate_weld.run_production(tmp_path / "pre", reference_path, calib, position, recipe, capture,
                                  check_cancel=lambda: None)
    assert calls == ["reference_initial", "reference_correction"]
    (feature, end), last_point = pending[-1]
    first_point = pending[-2][1]
    touch(feature, end, first_point + .1 * (first_point - last_point))
    with pytest.raises(ValueError, match="시작·끝 기록"):
        plate_weld.fit_upper_corners(reference_path, reference, geometry, square_only=square_only)
    touch(feature, end, last_point)
    fit = plate_weld.fit_upper_corners(reference_path, reference, geometry, square_only=square_only)
    assert fit["method"] == (plate_weld.SQUARE_CORNER_METHOD if square_only else plate_weld.FOUR_CORNER_METHOD)
    assert len(fit["touches"]) == len(landmarks) and fit["rms_mm"] < 1e-8
    fitted = plate_weld.fitted_upper_corner_transform(reference_path, fit)
    np.testing.assert_allclose(fitted.rotation, local.rotation, atol=1e-12)
    np.testing.assert_allclose(fitted.translation, local.translation, atol=1e-12)

    source = tmp_path / "posture.yaml"
    source.write_text("{}")
    old_axis = scan_axis if position == "1G" else -scan_axis
    by_pass = {}
    for k in recipe:
        states = {}
        for offset, axis_name in enumerate(("weld_start", "weld_end")):
            axis = -normal + (k + offset) * .06 * old_axis
            axis /= np.linalg.norm(axis)
            across = np.cross(old_axis, axis)
            across /= np.linalg.norm(across)
            quat = plate_weld.matrix_quat(np.c_[across, np.cross(axis, across), axis])
            states[axis_name] = {"position_m": tcp_from_aim(centre + length * offset * old_axis, quat, wire),
                                 "orientation_xyzw": quat, "names": names, "positions": [.1 * k] * 6}
        by_pass[k] = {"source": source, "states": states, "bevel_direction_world": "+X"}
    monkeypatch.setattr(plate_weld, "taught_postures", lambda _, passes, **kw: copy.deepcopy({k: by_pass[k] for k in passes}))

    production = tmp_path / "production"
    rescan = tmp_path / "after_root"
    production.mkdir()
    rescan.mkdir()
    result_path = plate_weld.run_production(production, reference_path, calib, position, recipe, capture,
                                            check_cancel=lambda: None, reference_fit=fit, bevel_direction="+X")
    rescan_result = plate_weld.run_rescan(rescan, result_path, calib, position, 1, capture,
                                         check_cancel=lambda: None, bevel_direction="+X")
    assert reference["weld_length_mm"] == pytest.approx(length * 1000.)
    assert calls[2:] == ["initial", "correction", "after_p1_initial", "after_p1_correction"]
    recorded = plate_weld.read_yaml(result_path)
    replayed = plate_weld.read_yaml(rescan_result)
    assert replayed["passes"][1] == recorded["passes"][1]
    assert recorded["registration_frame"] == replayed["registration_frame"] == plate_weld.DESIGN_REGISTRATION_FRAME
    assert captured_routes["after_p1_initial"] == [plate_weld.check_record(row) for row in recorded["scan_route"]]
    before, after_initial = (plate_section_registration(plate_weld.load_scan_geometry(scans[stage]))
                             for stage in ("reference_correction", "after_p1_initial"))
    alignment = replayed["rescan_route_alignment"]
    np.testing.assert_allclose(before.corrected @ np.asarray(alignment["rotation"]).T + alignment["translation_m"],
                               after_initial.corrected, atol=1e-12)
    for record, waypoint in zip(reference["route"], captured_routes["after_p1_correction"], strict=True):
        reference_tcp, _ = plate_weld.tcp_arrays(plate_weld.load_scan_pose(plate_weld.check_record(record)).tcp)
        actual_tcp, _ = plate_weld.tcp_arrays(plate_weld.load_scan_pose(waypoint).tcp)
        expected_tcp = rotate(2, -13.) @ (reference_tcp - centre) + centre + [.061, .017, .02]
        np.testing.assert_allclose(actual_tcp, expected_tcp, atol=1e-12)

    pose_labels = fp.ENDPOINT_POSES + tuple((name, name) for name, _ in fp.ADDITIONAL_POSES)
    first_local_poses = {}
    corrected_transforms = {}
    for result, stage, after_pass in ((recorded, "correction", 0), (replayed, "after_p1_correction", 1)):
        assert result["reference_fit"] == fit
        scan = scans[stage]
        raw = plate_weld.load_scan_geometry(scan)
        turn = rotate(2, -12. if after_pass else 17.)
        place = centre + ([.062, .015, .02] if after_pass else [.04, .027, .011])
        offset = place - turn @ centre
        rotation = turn @ known.rotation @ turn.T
        transform = PlateTouchTransform(rotation, turn @ known.translation + offset - rotation @ offset)
        corrected_transforms[stage] = transform
        passes = tuple(k for k in recipe if k > after_pass)
        postures = copy.deepcopy({k: by_pass[k] for k in passes})
        plate_section = plate_section_registration(raw)
        plate_weld.retarget_orientations(position, postures, raw, plate_section=plate_section)
        nominal = fp.four_pass_targets(scan, None, plate_weld._orientations(postures, position), position=position,
                                       passes=passes, plate_postures=postures, plate_after_pass=after_pass,
                                       wire_tcp_m=wire, plate_section=plate_section)
        cap = passes[-1]
        cap_ready = fp.four_pass_targets(scan, None, plate_weld._orientations(postures, position), position=position,
                                        passes=(cap,), plate_postures=postures, plate_after_pass=cap - 1,
                                        wire_tcp_m=wire, plate_section=plate_section)
        for end in plate_weld.ENDS:
            np.testing.assert_allclose(nominal[cap][f"aim_{end}"], cap_ready[cap][f"aim_{end}"], atol=1e-12)
        for k in passes:
            preview = plate_weld.pass_preview(result, calib, position, k, bevel_direction="+X")
            reg = plate_view_registration(preview)
            np.testing.assert_allclose(reg.axes[:, 2], transform.rotation @ raw["frame"].n, atol=1e-12)
            path = plate_weld.checked_pass_file(result, calib, position, k)
            corrected = plate_weld.pass_scan_geometry(path)
            np.testing.assert_allclose(corrected["ends"], transform.apply(raw["ends"]), atol=1e-12)
            doc = plate_weld.read_yaml(path)
            np.testing.assert_allclose(doc["weave_geometry"]["normal_world"], reg.axes[:, 2], atol=1e-12)
            pass_poses = plate_weld.read_pass_teaching_reference(path, k)
            motion = {"weld_scenario_stage": "weld_motion", "points": (pass_poses["start"], pass_poses["goal"]),
                      "usable_seam_start": pass_poses["start"]}
            contact = {"weld_scenario_stage": "start_contact"}
            policy = start_touch_policy(position, plate_normal_world=doc["weave_geometry"]["normal_world"])
            configure_start_touch([contact, motion], policy)
            assert contact["start_touch_nominal"] == pass_poses["start"]
            probe_start, probe_end = (plate_weld.tcp_arrays(pose)[0] for pose in contact["points"])
            np.testing.assert_allclose(probe_end - probe_start, -.015 * reg.axes[:, 2], atol=1e-12)
            if k == 1:
                across = {None: .005, "wall_nominal": .0025, "bevel_corner": .00275}[root_mode]
                design = doc["generated_from"]["plate_root_geometry"]
                assert design["root_gap_mm"] == 5.
                assert raw["root_gap_mm"] == pytest.approx(6.1)
                inset = (fp.load_target_adjustment(position) or {}).get("end_inset_m", 0.) if root_mode else 0.
                stations = [inset, reg.length - inset]
                np.testing.assert_allclose(preview.wire_points, reg.world([[s, across, 0.] for s in stations]),
                                           atol=1e-12)
                entry_height = .010 + fp.WAIT_LIFT_M
                opening_centre = (.005 + .010 * np.tan(np.deg2rad(30.))) / 2.
                assert design["wait_height_mm"] == pytest.approx(entry_height * 1e3)
                near_tips = {}
            else:
                expected = transform.apply([aim_from_tcp(*nominal[k][end], wire) for end in plate_weld.ENDS])
                np.testing.assert_allclose(preview.wire_points, expected, atol=1e-12)
                assert "plate_root_geometry" not in doc["generated_from"]
                assert doc["generated_from"]["plate_section"]["root_gap_mm"] == pytest.approx(5.)
                local_tips = (preview.wire_points - reg.corrected[0]) @ np.c_[reg.axes[:, 0], reg.section_axes]
                if after_pass:
                    np.testing.assert_allclose(local_tips, first_local_poses[k], atol=1e-12)
                else:
                    first_local_poses[k] = local_tips
            for label, field in pose_labels:
                evaluated = doc["poses"][field]["tcp_pose_world"]
                end_index = 0 if label in fp.START_SIDE_POSES else 1
                end = plate_weld.ENDS[end_index]
                tcp, q = nominal[k][end if k == 1 else label]
                position_m = list(evaluated["position_m"].values())
                quat = list(evaluated["orientation_xyzw"].values())
                np.testing.assert_allclose(quat_matrix(quat), transform.rotation @ quat_matrix(q), atol=1e-12)
                if k != 1:
                    np.testing.assert_allclose(position_m, transform.apply(tcp), atol=1e-12)
                elif label in ("start_wait", "goal_wait"):
                    tip = aim_from_tcp(position_m, quat, wire)
                    root = preview.wire_points[end_index]
                    np.testing.assert_allclose((tip - root) @ reg.axes[:, 2], entry_height, atol=1e-12)
                    opening = root + (tip - root) * (.010 / entry_height)
                    np.testing.assert_allclose(opening, reg.world([[stations[end_index], opening_centre, .010]])[0],
                                               atol=1e-12)
                    near_tips[end] = tip
                elif label in ("weld_wait", "weld_finish"):
                    tip = aim_from_tcp(position_m, quat, wire)
                    np.testing.assert_allclose(tip - near_tips[end], (fp.WELD_WAIT_LIFT_M - entry_height) * reg.axes[:, 2],
                                               atol=1e-12)
    monkeypatch.setenv("CONSTRUCT_PLATE_WELD_ROOT", str(tmp_path / "workspace"))
    post_weld_reference = plate_weld.reference_for_touch(reference_path, calib, position, "+X", latest_result=rescan_result)
    baseline, measured = plate_weld.validate_reference(post_weld_reference, calib, position)
    assert plate_weld.recorded_four_corners(post_weld_reference) == ()
    assert baseline["completed_pass"] == 1
    assert baseline["initial"] == replayed["rescan_initial"]
    assert baseline["scan"] == replayed["rescan"]
    assert baseline["route"] == replayed["scan_route"]
    correction = corrected_transforms["after_p1_correction"]
    for (landmark, end), point in zip(landmarks, correction.apply(plate_weld.opening_corners(baseline)[:len(landmarks)]),
                                      strict=True):
        touch(landmark, end, point, ref=post_weld_reference)
    post_weld_fit = plate_weld.fit_upper_corners(post_weld_reference, baseline, measured, square_only=square_only)
    regenerated = plate_weld.run_rescan(
        tmp_path / "regenerated", None, calib, position, 1, None, check_cancel=lambda: None,
        reference_path=post_weld_reference, conditions=recipe, reference_fit=post_weld_fit, bevel_direction="+X",
    )
    recovered = plate_weld.read_yaml(regenerated)
    assert recovered["completed_pass"] == 1 and 1 not in recovered["passes"]
    assert recovered["rescan"] == replayed["rescan"] and len(recovered["passes"]) == len(recipe) - 1
    assert plate_weld.reference_for_touch(post_weld_reference, calib, position, "+X",
                                          latest_result=regenerated) == post_weld_reference
    for number in recovered["passes"]:
        preview = plate_weld.pass_preview(recovered, calib, position, number, bevel_direction="+X")
        expected = plate_weld.pass_preview(replayed, calib, position, number, bevel_direction="+X")
        np.testing.assert_allclose(preview.wire_points, expected.wire_points, atol=1e-12)

    if square_only:
        corners = plate_weld.opening_corners(baseline, square_only=True)
        posture = plate_weld.file_record(source)
        flange_to_tcp = np.array([.22, .12, -.45])

        def record_pass(number, end, point, ref=post_weld_reference):
            state = by_pass[number]["states"]["weld_start" if end == "start" else "weld_end"]
            quat = state["orientation_xyzw"]
            tcp = Pose()
            tcp.orientation.x, tcp.orientation.y, tcp.orientation.z, tcp.orientation.w = quat
            xyz = tcp_from_aim(point, quat, wire)
            tcp.position.x, tcp.position.y, tcp.position.z = xyz
            flange = copy.deepcopy(tcp)
            flange.position.x, flange.position.y, flange.position.z = xyz - quat_matrix(quat) @ flange_to_tcp
            plate_weld.record_pass_touch(ref, number, end, tcp, flange, posture)

        for number in recipe:
            delta = [.001 * number, 0., .002 * number]
            for end, point in zip(plate_weld.ENDS, corners + delta, strict=True):
                record_pass(number, end, point)
        expected_tips = {}
        for basis in plate_weld.TOUCH_BASES:
            fits = {number: plate_weld.fit_pass_corners(post_weld_reference, baseline, measured, number, basis)
                    for number in recipe}
            bundle = plate_weld.pass_fit_set(basis, fits)
            offline = plate_weld.run_rescan(
                tmp_path / f"offline_{basis}", None, calib, position, 1, None, check_cancel=lambda: None,
                reference_path=post_weld_reference, conditions=recipe, reference_fit=bundle, bevel_direction="+X",
            )
            doc = plate_weld.read_yaml(offline)
            assert doc["completed_pass"] == 1 and doc["rescan"] == replayed["rescan"]
            assert set(doc["passes"]) == set(recipe) - {1}
            for number in doc["passes"]:
                preview = plate_weld.pass_preview(doc, calib, position, number, bevel_direction="+X")
                np.testing.assert_allclose(preview.transform.translation, [.001 * number, 0., .002 * number], atol=1e-12)
                np.testing.assert_allclose(preview.transform.rotation, np.eye(3), atol=1e-12)
                if number in expected_tips:
                    np.testing.assert_allclose(expected_tips[number], preview.wire_points, atol=1e-12)
                expected_tips[number] = preview.wire_points
        for number in (1, 2):
            for end, point in zip(plate_weld.ENDS, plate_weld.opening_corners(reference, square_only=True), strict=True):
                # The scanned upper edge can be short at just one end.
                goal_error = .004 * scan_axis if position == "1G" and end == "goal" else 0.
                record_pass(number, end, point + .001 * number * normal + goal_error, ref=reference_path)
        pre_fit = plate_weld.pass_fit_set("EOAT", {
            number: plate_weld.fit_pass_corners(reference_path, reference, geometry, number, "EOAT") for number in (1, 2)
        })
        saved = plate_weld.run_production(
            tmp_path / "offline_before_weld", reference_path, calib, position, recipe, None,
            check_cancel=lambda: None, reference_fit=pre_fit, bevel_direction="+X", saved_result=result_path,
        )
        saved_result = plate_weld.read_yaml(saved)
        assert set(saved_result["passes"]) == {1, 2} and saved_result["correction"] == recorded["correction"]
        if position == "1G":
            for number in saved_result["passes"]:
                residual = pre_fit["passes"][number]["residual_mm"]
                assert residual["square_top_start"] == pytest.approx(0., abs=1e-8)
                assert residual["square_top_goal"] == pytest.approx(4.)
                moved = plate_weld.pass_preview(saved_result, calib, position, number, bevel_direction="+X")
                placed = plate_view_registration(moved)
                taught = plate_weld.opening_corners(reference, square_only=True)[0] + .001 * number * normal
                turn = rotate(2, 17.)
                placed_start = centre + [.04, .027, .011] + turn @ (taught - centre)
                np.testing.assert_allclose((moved.wire_points - placed_start) @ placed.axes[:, 0],
                                           [.0006, length - .0006], atol=1e-10)   # START + / GOAL - one wire radius
                if number == 1:
                    top = moved.transform.apply(placed.top_section["square_top_m"][0])
                    np.testing.assert_allclose((moved.wire_points - top) @ placed.section_axes,
                                               [[.005, -.01], [.005, -.01]], atol=1e-10)
        latest = plate_weld.run_rescan(
            tmp_path / "offline_latest", rescan_result, calib, position, 1, None, check_cancel=lambda: None,
            reference_path=reference_path, conditions=recipe, reference_fit=pre_fit, bevel_direction="+X",
        )
        latest_result = plate_weld.read_yaml(latest)
        assert set(latest_result["passes"]) == {2} and latest_result["rescan"] == replayed["rescan"]
        preview = plate_weld.pass_preview(latest_result, calib, position, 2, bevel_direction="+X")
        np.testing.assert_allclose(preview.transform.translation, rotate(2, -12.) @ (.002 * normal), atol=1e-12)
        record_pass(2, "start", corners[0])
        with pytest.raises(ValueError, match="P2 터치 기록이 달라졌습니다"):
            plate_weld.checked_pass_file(doc, calib, position, 2)
        plate_weld.checked_pass_file(doc, calib, position, 3)

    touch("square_top", "start", true_corners[0] + [.0002, 0., 0.])
    with pytest.raises(ValueError, match="터치 기록이 달라졌습니다|기록한 파일이 변경되었습니다"):
        plate_weld.checked_pass_file(replayed, calib, position, 2)


@pytest.mark.parametrize("position", ["1G", "3G"])
@pytest.mark.parametrize("yaw_deg", [-20., 20.])
@pytest.mark.parametrize("landmark", [None, "bevel_top", "square_top"])
def test_flat_plate_workflow_transfers_both_touches_and_scans_an_aligned_route(
        tmp_path, monkeypatch, position, yaw_deg, landmark):
    if position == "1G":
        axis, normal = np.eye(3)[[0, 2]]
    else:
        axis, normal = np.eye(3)[[2, 1]]
    frame = SeamFrame.from_estimate(axis, normal)
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    translation = np.array([.011, .002, .003])
    ends = np.array([np.zeros(3), axis * .2])
    reference_detail = {"frame": frame, "bevel_sign_w": 1, "ends": ends}
    new_detail = {"frame": SeamFrame.from_estimate(rotation @ axis, rotation @ normal), "bevel_sign_w": 1,
                  "ends": ends @ rotation.T + translation}
    route = [tmp_path / side for side in ("c.yaml", "d.yaml")]
    for path in route:
        path.write_text("teaching")
    calibration = tmp_path / "calibration.yaml"
    calibration.write_text("calibration")
    reference = {"route": [plate_weld.file_record(path) for path in route], "wire_tcp_m": [0., 0., .018],
                 "calibration": plate_weld.file_record(calibration),
                 "root_wire_world_m": {"start": [0., 0., 0.], "goal": (axis * .2).tolist()}}
    aims = reference["root_wire_world_m"]
    if landmark is not None:
        upper = {name: {end: (np.asarray(aims[end]) + frame.to_world([0., across, .010])).tolist()
                       for end in plate_weld.ENDS}
                 for name, across in (("bevel_top", .006), ("square_top", -.005))}
        reference["opening_landmarks_world_m"] = upper
        aims = upper[landmark]
    ref_path = tmp_path / "reference.yaml"
    atomic_yaml(ref_path, reference)
    desired = {"start": [0., .002, .001], "goal": [.003, -.001, .004]}
    for end, adjust in desired.items():
        pose = Pose()
        pose.orientation.w = 1.
        point = aims[end] + frame.to_world(adjust) - [0., 0., .018]
        pose.position.x, pose.position.y, pose.position.z = point
        plate_weld.record_touch(ref_path, end, pose, landmark=landmark)
    offsets = plate_weld.touch_offsets(ref_path, reference, reference_detail, landmark=landmark)
    for end in desired:
        np.testing.assert_allclose(offsets[end], desired[end], atol=1e-12)
    monkeypatch.setattr(plate_weld, "validate_reference", lambda *_: (reference, reference_detail))
    monkeypatch.setattr(plate_weld, "load_scan_geometry", lambda *_: new_detail)
    passes = plate_weld.passes_for(position)
    posture = {"source": tmp_path / "posture.yaml", "states": {
        end: {"orientation_xyzw": [0., 0., 0., 1.], "names": [], "positions": [],
              "position_m": axis * station}
        for end, station in (("weld_start", 0.0), ("weld_end", 0.2))}}
    posture["source"].write_text("{}")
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
        np.testing.assert_allclose(kwargs["wire_tcp_m"], [0., 0., .018])
        for end in desired:
            np.testing.assert_allclose(plate_offsets[end], desired[end], atol=1e-12)
        scanned = new_detail["frame"]
        touch_delta = scanned.to_world(np.subtract(desired["goal"], desired["start"]))
        travel = new_detail["ends"][1] - new_detail["ends"][0] + touch_delta
        corrected = SeamFrame.from_estimate(travel, scanned.n)
        expected_turn = np.c_[corrected.u, corrected.w, corrected.n] @ np.c_[frame.u, frame.w, frame.n].T
        for k in passes:
            np.testing.assert_allclose(quat_matrix(plate_postures[k]["states"]["weld_end"]["orientation_xyzw"]),
                                       expected_turn, atol=1e-12)
            atomic_yaml(out_dir / f"pass_{k}.yaml", {"pass": k})
        return out_dir, {k: {} for k in passes}

    monkeypatch.setattr(plate_weld.scan_four_pass, "write_four_pass_teaching", export)
    monkeypatch.setattr(plate_weld, "touch_offsets", lambda *_a, **_kw: pytest.fail("recomputed the saved fit"))
    recipe = {k: {"weld_current_raw": 190 + k} for k in passes}
    fit = plate_weld.reference_fit_record(plate_weld.touch_records(ref_path, landmark), offsets, landmark=landmark)
    output = plate_weld.run_production(tmp_path, ref_path, None, position, recipe, capture, check_cancel=lambda: None,
                                       reference_fit=fit)
    assert stages == ["initial", "correction"]
    report = plate_weld.read_yaml(output)
    assert report["reference_fit"] == fit
    assert [report["passes"][k]["recipe"] for k in passes] == list(recipe.values())
    with pytest.raises(ValueError, match="터치 기록이 달라졌습니다"):
        plate_weld.run_production(tmp_path, ref_path, None, position, recipe, capture, check_cancel=lambda: None,
                                  reference_fit={**fit, "touches": []})
    assert stages == ["initial", "correction"]

    after = tmp_path / "after"
    after.mkdir()
    tracked = []
    legacy_review = "previous manual P1 comparison"
    atomic_yaml(output, {**report, "completed_root_review": {"reason": legacy_review}})

    stages = []
    updated_paths = [after / name for name in ("aligned-c", "aligned-d")]
    for waypoint in updated_paths:
        waypoint.write_text("new correction route")
    drift = np.array([.007, .003, -.002])
    final_drift = np.array([-.002, .001, .003])
    after_initial = {**new_detail, "ends": new_detail["ends"] + drift}
    after_correction = {**after_initial, "ends": after_initial["ends"] + final_drift}
    geometries = {after / "after_p1_initial": after_initial, after / "after_p1_correction": after_correction}
    monkeypatch.setattr(plate_weld, "load_scan_geometry", lambda path: geometries.get(path, new_detail))

    def rescan(stage, paths, use_ik):
        stages.append(stage)
        assert (paths, use_ik) == (measured_paths if stage.endswith("initial") else updated_paths, True)
        return after / stage

    def align_rescan(paths, run, rot, shift):
        assert paths == measured_paths
        np.testing.assert_allclose(rot, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(shift, drift, atol=1e-12)
        return updated_paths

    monkeypatch.setattr(plate_weld, "aligned_route", align_rescan)
    monkeypatch.setattr(plate_weld, "read_pass_posture_poses", lambda _: copy.deepcopy(posture))
    monkeypatch.setattr(plate_weld, "load_pass_posture_poses", lambda *_: pytest.fail("rescan used new teaching"))

    def remaining(scan, correction, *, out_dir, passes, plate_after_pass, **kwargs):
        assert scan == after / "after_p1_correction" and plate_after_pass == 1
        np.testing.assert_allclose(kwargs["wire_tcp_m"], [0., 0., .018])
        assert kwargs["plate_offsets"] == fit["offsets_seam_m"]
        tracked.extend(passes)
        for k in passes:
            atomic_yaml(out_dir / f"pass_{k}.yaml", {"pass": k, "measured_after": 1})
        return out_dir, {k: {"target_review_required": ["unobserved"]} if k == 3 else {} for k in passes}

    monkeypatch.setattr(plate_weld.scan_four_pass, "write_four_pass_teaching", remaining)
    result = plate_weld.run_rescan(after, output, None, position, 1, rescan, check_cancel=lambda: None)
    updated = plate_weld.read_yaml(result)
    assert stages == ["after_p1_initial", "after_p1_correction"]
    assert updated["rescan_initial"]["folder"] == str(after / stages[0])
    assert updated["rescan"]["folder"] == str(after / stages[1])
    assert updated["scan_route"] == [plate_weld.file_record(path) for path in updated_paths]
    assert tracked == list(passes[1:])
    assert updated["passes"][1] == report["passes"][1]
    assert updated["reference_fit"] == fit
    assert updated["completed_pass"] == 1
    assert "completed_root_review" not in updated
    assert updated["passes"][2]["review"] == []
    assert updated["passes"][3]["review"] == ["unobserved"]
    assert updated["passes"][2]["file"] != report["passes"][2]["file"]
    with pytest.raises(ValueError, match="순서대로"):
        plate_weld.run_rescan(after, result, None, position, 3, rescan, check_cancel=lambda: None)


@pytest.mark.parametrize("position", ["1G", "3G"])
@pytest.mark.parametrize("reverse_travel,flip_bevel", [(False, False), (False, True), (True, False), (True, True)])
def test_each_pass_preserves_its_own_angles_on_the_first_scan_of_a_new_placement(position, reverse_travel, flip_bevel):
    from construct_robot.core.scan_reference import aim_from_tcp, tcp_from_aim, unit

    axis, normal = np.eye(3)[[1, 2] if position == "1G" else [2, 1]]
    measured = SeamFrame.from_estimate(axis + .3 * np.cross(normal, axis), normal + .1 * axis)
    geometry = {"frame": measured, "ends": np.array([[.1, .2, .3], [.1, .2, .3] + .2 * measured.u]),
                "weld_direction": "E->S" if reverse_travel else "S->E",
                "bevel_sign_w": -1 if flip_bevel else 1}
    postures, taught_angles = {}, {}
    wire = plate_weld.touch_wire()
    for number, shift in ((1, -.08), (2, .04)):
        frame = SeamFrame.from_estimate(axis + shift * np.cross(normal, axis), normal)
        states = {}
        for end, station, work in (("weld_start", 0.0, .1 * number), ("weld_end", .2, .15 * number)):
            torch = unit(.2 * frame.u + work * frame.w - frame.n)
            x = unit(np.cross(frame.u, torch))
            quat = plate_weld.matrix_quat(np.c_[x, np.cross(torch, x), torch])
            tcp = tcp_from_aim(frame.u * station, quat, wire)
            np.testing.assert_allclose(aim_from_tcp(tcp, quat, wire), frame.u * station, atol=1e-12)
            states[end] = {"position_m": tcp, "orientation_xyzw": quat}
            taught_angles[number, end] = frame.to_local(torch)
        postures[number] = {"states": states}

    plate_weld.retarget_orientations(position, postures, geometry)
    axes = np.c_[(-1 if reverse_travel else 1) * measured.u, (-1 if flip_bevel else 1) * measured.w, measured.n]
    for number, posture in postures.items():
        for end, state in posture["states"].items():
            q = quat_matrix(state["orientation_xyzw"])
            np.testing.assert_allclose(axes.T @ q[:, 2], taught_angles[number, end], atol=1e-12)
            assert np.linalg.det(q) == pytest.approx(1.)


@pytest.mark.parametrize("position,next_pass", [("1G", 2), ("1G", 3), ("1G", 4), ("3G", 2), ("3G", 3)])
@pytest.mark.parametrize("with_fit", [False, True])
@pytest.mark.parametrize("bevel_flip", [False, True])
def test_resume_after_taught_weld_uses_saved_fit_and_fixed_bevel(tmp_path, monkeypatch, position, next_pass, with_fit,
                                                               bevel_flip):
    C, D, reference_path, posture_path = (tmp_path / name for name in ("C", "D", "reference.yaml", "torch.yaml"))
    for path in (C, D, reference_path, posture_path):
        path.write_text("{}")
    fit = None
    if with_fit:
        for end in plate_weld.ENDS:
            pose = Pose()
            pose.orientation.w = 1.
            plate_weld.record_touch(reference_path, end, pose)
        fit = plate_weld.reference_fit_record(plate_weld.touch_records(reference_path),
                                               {"start": [.021, .016, .003], "goal": [.022, .018, .004]})
    reference = {"scan": {"folder": str(tmp_path / "reference"), "files": []},
                 "route": [plate_weld.file_record(path) for path in (C, D)]}
    initial = tmp_path / "fresh_initial"
    scan = tmp_path / "fresh_correction"
    axis, normal = np.eye(3)[[1, 2] if position == "1G" else [2, 1]]
    frame = SeamFrame.from_estimate(axis, normal)
    old = {"frame": frame, "ends": np.array([np.zeros(3), .2 * axis]), "bevel_sign_w": 1}
    shift = np.array([.03, -.02, .01])
    current = {**old, "ends": old["ends"] + shift, "bevel_sign_w": -1 if bevel_flip else 1}
    bevel_direction = "+X" if current["bevel_sign_w"] * frame.w[0] > 0.0 else "-X"
    monkeypatch.setattr(plate_weld, "validate_reference", lambda *_: (reference, old))
    monkeypatch.setattr(plate_weld, "load_scan_geometry", lambda path: current if path in (initial, scan) else old)
    monkeypatch.setattr(plate_weld, "scan_record", lambda path: {"folder": str(path), "files": []})
    monkeypatch.setattr(plate_weld, "touch_offsets", lambda *a, **kw: pytest.fail("used old P1 touches"))
    remaining = tuple(k for k in plate_weld.passes_for(position) if k >= next_pass)
    torch_z = .6 * frame.w - .8 * frame.n
    torch_quat = plate_weld.matrix_quat(np.c_[frame.u, np.cross(torch_z, frame.u), torch_z])

    def posture_for(key, passes, *, pass_records):
        assert (key, passes, pass_records) == (position, remaining, None)
        return {k: {"source": posture_path, "states": {
            state: {"names": [], "positions": [], "orientation_xyzw": torch_quat, "position_m": axis * length}
            for state, length in (("weld_start", 0.), ("weld_end", .2))}}
                for k in passes}

    def capture(stage, route, use_ik):
        assert (route, use_ik) == ([C, D], True)
        assert stage in (f"after_p{next_pass - 1}_initial", f"after_p{next_pass - 1}_correction")
        return initial if stage.endswith("initial") else scan

    def align(route, _out, rotation, translation):
        np.testing.assert_allclose(rotation, np.eye(3))
        np.testing.assert_allclose(translation, shift)
        return route

    def export(source, correction, *, passes, plate_offsets, plate_after_pass, plate_postures, out_dir, **_kwargs):
        assert source == scan and correction is None
        assert plate_offsets == (fit["offsets_seam_m"] if with_fit else None)
        assert passes == remaining and plate_after_pass == next_pass - 1
        out_dir.mkdir()
        travel = .2 * axis
        if with_fit:
            travel += frame.to_world(np.subtract(plate_offsets["goal"], plate_offsets["start"]))
        measured = SeamFrame.from_estimate(travel, frame.n)
        for k in passes:
            q = plate_postures[k]["states"]["weld_start"]["orientation_xyzw"]
            np.testing.assert_allclose(measured.to_local(quat_matrix(q)[:, 2]),
                                       [0., -.6 if bevel_flip else .6, -.8], atol=1e-12)
            atomic_yaml(out_dir / f"pass_{k}.yaml", {"pass": k})
        return out_dir, {k: {} for k in passes}

    monkeypatch.setattr(plate_weld, "taught_postures", posture_for)
    monkeypatch.setattr(plate_weld, "aligned_route", align)
    monkeypatch.setattr(plate_weld.scan_four_pass, "write_four_pass_teaching", export)
    recipes = {k: {"weld_current_raw": 190 + k} for k in remaining}
    if bevel_flip:
        with pytest.raises(ValueError, match="베벨 면"):
            plate_weld.run_rescan(tmp_path, None, None, position, next_pass - 1, capture,
                                  check_cancel=lambda: None, reference_path=reference_path, conditions=recipes,
                                  reference_fit=fit)
        assert not (tmp_path / "passes").exists()
    path = plate_weld.run_rescan(tmp_path, None, None, position, next_pass - 1, capture,
                                 check_cancel=lambda: None, reference_path=reference_path, conditions=recipes,
                                 reference_fit=fit, bevel_direction=bevel_direction)
    result = plate_weld.read_yaml(path)
    assert result["rescan_initial"]["folder"] == str(initial)
    assert result["rescan"]["folder"] == str(scan)
    assert result["manual_resume"] and result.get("reference_fit") == fit and "previous" not in result
    assert result["bevel_direction_world"] == bevel_direction
    assert result["touches"] == (fit["touches"] if with_fit else [])
    assert result["completed_pass"] == next_pass - 1
    assert {k: row["recipe"] for k, row in result["passes"].items()} == recipes


def test_incompatible_wire_touch_fit_cannot_start_a_rescan_or_load_an_old_target(tmp_path, monkeypatch):
    reference_path = tmp_path / "reference.yaml"
    atomic_yaml(reference_path, {})
    pose = Pose()
    pose.orientation.w = 1.
    for end in plate_weld.ENDS:
        plate_weld.record_touch(reference_path, end, pose)
        path = reference_path.with_name(f"touch_{end}.yaml")
        atomic_yaml(path, {**plate_weld.read_yaml(path), "wire_tcp_m": [0., -.004, .026]})
    touches = plate_weld.touch_records(reference_path)
    legacy_fit = {"touches": touches, "offsets_seam_m": {end: [.022, .020, .006] for end in plate_weld.ENDS}}
    report = {"position": "1G", "reference": plate_weld.file_record(reference_path), "touches": touches,
              "reference_fit": legacy_fit, "passes": {2: {}}}
    monkeypatch.setattr(plate_weld, "validate_reference", lambda *_: ({}, {}))

    with pytest.raises(ValueError, match="Connection 탭 와이어 18 mm"):
        plate_weld.run_rescan(tmp_path, None, None, "1G", 1, lambda *_: pytest.fail("scan started"),
                              check_cancel=lambda: None, reference_path=reference_path, reference_fit=legacy_fit)
    with pytest.raises(ValueError, match="Connection 탭 와이어 18 mm"):
        plate_weld.checked_pass_file(report, None, "1G", 2)

    for end in plate_weld.ENDS:
        plate_weld.record_touch(reference_path, end, pose)
    current_fit = plate_weld.reference_fit_record(plate_weld.touch_records(reference_path),
                                                   legacy_fit["offsets_seam_m"])
    assert plate_weld.fitted_offsets(reference_path, current_fit) == legacy_fit["offsets_seam_m"]


@pytest.mark.parametrize("direction, normal, bevel, match", [
    (-1., 1., 1, "이음매 방향"),
    (1., 1., -1, "베벨 면"),
    (1., -1., 1, "앞면 방향"),
])
def test_flat_plate_registration_preserves_direction_and_face(direction, normal, bevel, match):
    u, n = np.eye(3)[[2, 1]]
    reference = {"frame": SeamFrame.from_estimate(u, n), "bevel_sign_w": 1}
    measured = {"frame": SeamFrame.from_estimate(direction * u, normal * n), "bevel_sign_w": bevel}
    with pytest.raises(ValueError, match=match):
        plate_weld.registration(reference, measured)


def test_plate_joint_path_allows_long_travel_and_rejects_crossing_the_wrist_singularity():
    from construct_robot.core.plate_motion import check_plate_joint_path

    names = [f"right_manipulator_joint{i}" for i in range(1, 7)]
    start = [280, 65, 100, 190, 30, 95]
    end = [300, 60, 125, 200, 60, 90]
    check_plate_joint_path(names, np.radians([start, end]))
    check_plate_joint_path(names, np.radians([start, [280, 65, 100, 262.9, 30, 95], end]))
    with pytest.raises(ValueError, match="손목"):
        check_plate_joint_path(names, np.radians([start, [280, 65, 100, 190, -10, 95]]))


@pytest.mark.parametrize("collision_free", [True, False])
def test_plate_scan_ik_retries_an_equivalent_seed_without_flipping_the_wrist(collision_free):
    from construct_robot.nodes.weld_runtime_node import WeldGuiNode

    names = tuple(f"right_manipulator_joint{i}" for i in range(1, 7))
    current = np.radians([297.2, 58.6, 123.8, 34.0, -68.5, -107.6])
    taught = np.radians([270.4, 54.8, 115.1, -269.2, 18.0, 180.2])
    wrong_wrist = np.radians([264.5, 55.5, 110.9, 61.0, 23.8, -171.4])
    same_wrist = np.radians([264.5, 55.5, 110.9, -119.0, -23.8, 8.6])
    fallbacks = []

    def solve(step, target):
        seed = step["positions"]
        if seed[3] < 0.0 and seed[4] < 0.0:
            fallbacks.append(seed)
            return same_wrist
        return wrong_wrist

    def validate(group, joint_names, solution):
        np.testing.assert_allclose(solution, same_wrist)
        return collision_free, None, None

    node = SimpleNamespace(
        latest_joint_positions=dict(zip(names, current)), _cleaner_corrected_joint_target=solve,
        check_state_validity=validate,
    )
    step = dict(planning_group=plate_weld.GROUP, joint_names=names, positions=current,
                plate_joint_path=True, plate_ik_seed=taught)
    if collision_free:
        np.testing.assert_allclose(WeldGuiNode._closest_corrected_joint_target(node, step, Pose()), same_wrist)
    else:
        with pytest.raises(RuntimeError, match="MoveIt rejected"):
            WeldGuiNode._closest_corrected_joint_target(node, step, Pose())
    assert fallbacks and any(np.allclose(seed, same_wrist) for seed in fallbacks)


def test_scan_approach_passes_the_measured_wrist_branch_to_moveit():
    from construct_robot.nodes.weld_runtime_node import WeldGuiNode

    names = [f"right_manipulator_joint{i}" for i in range(1, 7)]
    bounds = tuple(np.radians([-175., -5.]))
    recorded = []

    def plan(_client, goal, _label, **kwargs):
        assert goal.planning_options.plan_only
        recorded.extend(goal.request.path_constraints.joint_constraints)
        return SimpleNamespace(error_code=SimpleNamespace(val=-2))

    node = SimpleNamespace(validate_named_pose_recall=lambda *a: None, move_group_client="plan",
                           _send_action_goal_and_wait=plan)
    step = {"pose_name": "scan_start", "pose_label": "Scan start", "planning_group": plate_weld.GROUP,
            "joint_names": names, "positions": [0.0] * 6, "velocity_scale": .1, "use_joint_planning": True,
            "plate_joint_path": True, "plate_scan_wrist_bounds": bounds}

    WeldGuiNode.run_sequence_named_pose(node, step, False)

    constraint, = recorded
    assert constraint.joint_name == names[4]
    assert constraint.position - constraint.tolerance_below == pytest.approx(bounds[0])
    assert constraint.position + constraint.tolerance_above == pytest.approx(bounds[1])


@pytest.mark.parametrize("wrist_flip", [False, True])
def test_plate_joint_execution_rejects_a_wrist_flip_regardless_of_travel(wrist_flip):
    from moveit_msgs.msg import RobotTrajectory
    from trajectory_msgs.msg import JointTrajectoryPoint

    from construct_robot.nodes.weld_runtime_node import WeldGuiNode

    trajectory = RobotTrajectory()
    trajectory.joint_trajectory.joint_names = [f"right_manipulator_joint{i}" for i in range(1, 7)]
    trajectory.joint_trajectory.points = [
        JointTrajectoryPoint(positions=np.radians(q).tolist())
        for q in ([280, 65, 100, 190, 30, 95], [280, 65, 100, 262.9, -30 if wrist_flip else 30, 95])
    ]
    calls = []
    node = SimpleNamespace(move_group_client="plan", execute_trajectory_client="execute")
    node._check_plate_joint_plan = lambda step, path: WeldGuiNode._check_plate_joint_plan(node, step, path)
    node._moveit_joint_limits = lambda names: [
        {"velocity": 1., "acceleration": 1., "jerk": 1.} for _ in names
    ]

    def send(client, goal, label):
        calls.append(client)
        return SimpleNamespace(error_code=SimpleNamespace(val=1), planned_trajectory=trajectory)

    node._send_action_goal_and_wait = send
    step = {"pose_label": "평판 WAIT", "plate_joint_path": True, "velocity_scale": .2}
    ok, text = WeldGuiNode._plan_and_execute_joint_line(node, step, None)
    if wrist_flip:
        assert not ok and "손목" in text and calls == ["plan"]
    else:
        assert ok and calls == ["plan", "execute"]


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


def test_recommended_view_uses_taught_scan_axis_and_keeps_it_when_c_and_d_are_swapped(monkeypatch):
    optical = np.eye(4)
    optical[:3, 3] = [0.040, -0.050, 0.060]
    ends = np.array([[0.42, -1.2, 0.56], [0.42, -1.0, 0.56]])
    axes = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    view = dict(nominal_axis_world=[1., .1, 0.], nominal_normal_world=[0., 0., 1.],
                optical_orientation_xyzw=[1., 0., 0., 0.])
    monkeypatch.setattr(plate_weld, "scan_view", lambda _: view)
    monkeypatch.setattr(plate_weld, "tcp_from_optical", lambda *_: optical)
    poses = [Pose() for _ in ends]
    for pose, end in zip(poses, ends):
        pose.position.x, pose.position.y, pose.position.z = end
        pose.orientation.w = 1.
    monkeypatch.setattr(plate_weld, "load_scan_pose", lambda path: SimpleNamespace(tcp=poses[path]))
    monkeypatch.setattr(plate_weld, "taught_postures", lambda *_: pytest.fail("the scan used welding poses"))

    current = Pose()
    current.position.x, current.position.y, current.position.z = 0.1, -1.8, 1.1
    current.orientation.w = 1.
    xyz, _ = plate_weld.tcp_arrays(current)
    fixed, pivot, *shifted = plate_weld.recommended_scan_poses("1G", current, "calib.yaml", route=(0, 1))
    np.testing.assert_allclose(plate_weld.tcp_arrays(fixed)[0], xyz)
    origin = xyz + optical[:3, 3]
    expected_rotation = axes @ quat_matrix(view["optical_orientation_xyzw"])
    for pose, advance in zip([pivot, *shifted], (0., .08, -.08, .16, -.16), strict=True):
        tcp_xyz, quat = plate_weld.tcp_arrays(pose)
        np.testing.assert_allclose(quat_matrix(quat), expected_rotation, atol=1e-12)
        np.testing.assert_allclose(tcp_xyz + expected_rotation @ optical[:3, 3], origin + advance * axes[:, 0])
    reversed_view = next(plate_weld.recommended_scan_poses("1G", current, "calib.yaml", route=(1, 0)))
    np.testing.assert_allclose(plate_weld.tcp_arrays(reversed_view)[1], plate_weld.tcp_arrays(fixed)[1])
    fallback = next(plate_weld.recommended_scan_poses("1G", current, "calib.yaml"))
    assert not np.allclose(plate_weld.tcp_arrays(fallback)[1], plate_weld.tcp_arrays(fixed)[1])


def test_reference_scan_saves_geometry_without_welding_teaching(tmp_path, monkeypatch):
    estimate = tmp_path / "hongik_estimate"
    (estimate / "kiro").mkdir(parents=True)
    for name in plate_weld.ESTIMATE_FILES:
        (estimate / name).write_text("{}")
    (estimate / "estimate.json").write_text(json.dumps({
        "u": [1., 0., 0.], "n_plate": [0., 0., 1.], "bevel_sign_w": -1,
        "ends": {"S": {"point_m": [0., 0., .6]}, "E": {"point_m": [.2, 0., .6]}},
    }))
    paths = [tmp_path / name for name in ("C.yaml", "D.yaml")]
    calib = tmp_path / "calib.yaml"
    for path in (*paths, calib):
        path.write_text("{}")
    monkeypatch.setattr(plate_weld, "taught_postures", lambda *_: pytest.fail("the scan used welding poses"))
    reference = plate_weld.create_reference(tmp_path, tmp_path, paths, calib, "1G", "S->E")
    data, geometry = plate_weld.validate_reference(reference, calib, "1G")
    np.testing.assert_allclose(geometry["ends"], [[0., 0., .6], [.2, 0., .6]])
    assert "p1_posture" not in data and "root_wire_world_m" not in data

    wire = np.array([0., 0., .018])
    points = {"start": [0., .003, .602], "goal": [.2, .001, .599]}
    for name, point in points.items():
        pose = Pose()
        pose.orientation.w = 1.
        pose.position.x, pose.position.y, pose.position.z = np.asarray(point) - wire
        np.testing.assert_allclose(plate_weld.record_touch(reference, name, pose), point)
        old_path = reference.with_name(f"touch_{name}.yaml")
        old_touch = plate_weld.read_yaml(old_path)
        old_touch.update(wire_tcp_m=[0., 0., .026], wire_world_m=(np.asarray(point) + [0., 0., .008]).tolist())
        atomic_yaml(old_path, old_touch)
    monkeypatch.setattr(plate_weld, "taught_postures", lambda *_: {1: {}})
    monkeypatch.setattr(plate_weld, "_orientations", lambda *_: {})
    nominal = dict(zip(("start", "goal"), ((end - wire, [0., 0., 0., 1.]) for end in geometry["ends"])))
    def targets(*args, wire_tcp_m, **kwargs):
        np.testing.assert_allclose(wire_tcp_m, wire)
        return {1: nominal}

    monkeypatch.setattr(plate_weld.scan_four_pass, "four_pass_targets", targets)
    offsets = plate_weld.touch_offsets(reference, data, geometry)
    np.testing.assert_allclose(offsets["start"], [0., .003, .002])
    np.testing.assert_allclose(offsets["goal"], [0., .001, -.001])


@pytest.mark.parametrize("position", ["1G", "3G"])
def test_reference_pair_centres_the_taught_view_and_saves_the_correction_as_reference(tmp_path, monkeypatch, position):
    from construct_robot.application import kiro_estimate

    u, n = np.eye(3)[[1, 2] if position == "1G" else [2, 1]]
    frame = SeamFrame.from_estimate(u, n)
    centre = np.array([-.10, -.60, .30])
    first = {"frame": frame, "ends": np.array([centre - .1 * u, centre + .1 * u]),
             "bevel_sign_w": int(np.sign(frame.w[0]))}
    second = {**first, "ends": first["ends"] + .001 * n}
    tilt = np.radians(17.)
    ray = -n * np.cos(tilt) + frame.w * np.sin(tilt)
    quat = plate_weld.matrix_quat(np.column_stack((u, np.cross(ray, u), ray)))
    optics = np.eye(4)
    optics[:3, 3] = [.012, .018, .020]
    path_axis = u + .2 * frame.w
    paths = [tmp_path / name for name in ("C.yaml", "D.yaml")]
    names = [f"right_manipulator_joint{i}" for i in range(1, 7)]
    for path, station in zip(paths, (-.16, .16), strict=True):
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = centre + .4 * n + .04 * frame.w + station * path_axis
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = quat
        plate_weld.save_initial_state_yaml(path, plate_weld.GROUP, names, [.2] * 6, pose)
    calib = tmp_path / "calib.yaml"
    calib.write_text("calibration")
    stages = []
    monkeypatch.setattr(plate_weld, "tcp_from_optical", lambda _: optics)
    monkeypatch.setattr(kiro_estimate, "to_groove_centre", lambda *_: centre)
    monkeypatch.setattr(kiro_estimate, "uphill_direction", lambda _: "S->E")
    landmarks = {end: point.tolist() for end, point in zip(plate_weld.ENDS, second["ends"])}
    square = {end: (point - .01 * frame.w).tolist() for end, point in zip(plate_weld.ENDS, second["ends"])}
    monkeypatch.setattr(kiro_estimate, "measured_opening_landmarks", lambda scan, _: {"bevel_top": landmarks, "square_top": square}
                        if scan.name == "reference_correction" else pytest.fail("used the first scan for alignment"))
    monkeypatch.setattr(plate_weld, "load_scan_geometry", lambda path: first if path.name.endswith("initial") else second)
    monkeypatch.setattr(plate_weld, "scan_record", lambda path: {"folder": str(path), "files": []})

    def capture(stage, route, use_ik):
        stages.append(stage)
        if stage.endswith("initial"):
            assert route == paths and not use_ik
        else:
            assert route != paths and use_ik
            corrected = [plate_weld.load_scan_pose(path) for path in route]
            positions = [plate_weld.tcp_arrays(pose.tcp)[0] for pose in corrected]
            np.testing.assert_allclose((positions[1] - positions[0]) / np.linalg.norm(positions[1] - positions[0]), u,
                                       atol=1e-12)
            rotation = quat_matrix(plate_weld.tcp_arrays(corrected[0].tcp)[1])
            origin = np.mean(positions, axis=0) + rotation @ optics[:3, 3]
            new_ray = rotation[:, 2]
            assert new_ray @ n == pytest.approx(ray @ n)
            hit = origin + new_ray * ((centre - origin) @ n) / (new_ray @ n)
            np.testing.assert_allclose(hit, centre, atol=1e-12)
        return tmp_path / stage

    path = plate_weld.run_reference(tmp_path, paths, calib, position, "S->E", capture,
                                    check_cancel=lambda: None, bevel_direction="+X")
    result = plate_weld.read_yaml(path)
    assert stages == ["reference_initial", "reference_correction"]
    assert result["initial"]["folder"] == str(tmp_path / stages[0])
    assert result["scan"]["folder"] == str(tmp_path / stages[1])
    assert result["opening_landmarks_world_m"]["bevel_top"] == landmarks
    assert result["opening_landmarks_world_m"]["square_top"] == square
    assert result["touch_mode"] == plate_weld.PASS_CORNER_METHOD


@pytest.mark.parametrize("position,completed", [("1G", 4), ("3G", 3)])
def test_scanning_after_the_last_pass_saves_both_captures_without_generating_weld_goals(
        tmp_path, monkeypatch, position, completed):
    ref_path = tmp_path / "reference.yaml"
    paths = [tmp_path / name for name in ("C.yaml", "D.yaml")]
    for path in paths:
        path.write_text("teaching")
    reference = {"scan": {"folder": str(tmp_path / "seed"), "files": []},
                 "route": [plate_weld.file_record(path) for path in paths]}
    atomic_yaml(ref_path, reference)
    frame = SeamFrame.from_estimate([0., 1., 0.], [0., 0., 1.])
    detail = {"frame": frame, "ends": np.array([[0., 0., 0.], [0., .2, 0.]]), "bevel_sign_w": -1}
    monkeypatch.setattr(plate_weld, "validate_reference", lambda *_: (reference, detail))
    monkeypatch.setattr(plate_weld, "load_scan_geometry", lambda _: detail)
    monkeypatch.setattr(plate_weld, "aligned_route", lambda *_: paths)
    monkeypatch.setattr(plate_weld, "scan_record", lambda path: {"folder": str(path), "files": []})
    monkeypatch.setattr(plate_weld, "taught_postures", lambda *a, **kw: pytest.fail("read weld postures"))
    monkeypatch.setattr(plate_weld.scan_four_pass, "write_four_pass_teaching",
                        lambda *a, **kw: pytest.fail("generated weld poses"))
    stages = []

    def capture(stage, route, use_ik):
        assert route == paths and use_ik
        stages.append(stage)
        return tmp_path / stage

    result_path = plate_weld.run_rescan(tmp_path, None, None, position, completed, capture,
                                         check_cancel=lambda: None, reference_path=ref_path)
    result = plate_weld.read_yaml(result_path)
    assert stages == [f"after_p{completed}_initial", f"after_p{completed}_correction"]
    assert result["rescan_initial"]["folder"] == str(tmp_path / stages[0])
    assert result["rescan"]["folder"] == str(tmp_path / stages[1])
    assert result["completed_pass"] == completed and result["passes"] == {} and result["pass_folder"] is None


def test_panel_verifies_once_after_worker_and_discards_obsolete_refresh(tmp_path, monkeypatch):
    import queue
    import threading
    import tkinter as tk
    from construct_robot.gui.plate_weld_panel import PlateWeldPanel

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    root.withdraw()
    posted = queue.Queue()
    host = SimpleNamespace(
        root=root, fake_arc_enabled=tk.BooleanVar(master=root), fake_arc_changed=lambda: None,
        precision_sensing_test_panel=SimpleNamespace(scan_point_path=lambda name: tmp_path / name),
        post=lambda callback, *args: posted.put((callback, args)),
    )
    monkeypatch.setenv("CONSTRUCT_PLATE_WELD_ROOT", str(tmp_path))
    try:
        panel = PlateWeldPanel(host, root)
        host.node = object()
        calls = []
        read = panel._read_panel_records

        def observed(*args):
            calls.append(threading.get_ident())
            return read(*args)

        monkeypatch.setattr(panel, "_read_panel_records", observed)
        panel.refresh()
        stale_show, stale_args = posted.get(timeout=5)
        panel._worker(lambda: "new", lambda value: panel._save("1G", {"mark": value}))
        assert panel.reference_button.instate(("disabled",))
        stale_show(*stale_args)
        assert panel.reference_button.instate(("disabled",))
        done, args = posted.get(timeout=5)
        done(*args)
        assert panel.reference_button.instate(("disabled",))
        show, args = posted.get(timeout=5)
        show(*args)
        assert panel.reference_button.instate(("!disabled",))
        stale_show(*stale_args)
        assert panel.state["mark"] == "new"
        assert len(calls) == 2 and threading.get_ident() not in calls
        assert panel.weld_button.instate(("disabled",))
    finally:
        root.destroy()


def test_plate_panel_keeps_unprepared_motion_and_recipe_loading_disabled(tmp_path, monkeypatch):
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    root.withdraw()
    from construct_robot.gui.plate_weld_panel import PlateWeldPanel
    monkeypatch.setenv("CONSTRUCT_PLATE_WELD_ROOT", str(tmp_path))
    host = SimpleNamespace(root=root, fake_arc_enabled=tk.BooleanVar(master=root, value=True), fake_arc_changed=lambda: None,
                           precision_sensing_test_panel=SimpleNamespace(scan_point_path=lambda x: tmp_path / x))
    try:
        panel = PlateWeldPanel(host, root)
        assert panel.run_button.instate(("disabled",))
        assert panel.rescan_button.instate(("disabled",))
        assert panel.load_button.instate(("disabled",))
        assert all(button.instate(("disabled",)) for button in panel.endpoint_buttons)
        assert panel.weld_button.instate(("disabled",)) and panel.weld_stop_button.instate(("disabled",))
        assert panel.route_button.instate(("disabled",))
        assert not panel.fit_button.instate(("!disabled",))
        assert panel.length_mm.get() == "200"
        panel.length_mm.set("380")
        panel.refresh()
        assert panel.length_mm.get() == "380"
        panel.state["initial_route"] = [str(tmp_path / "old_weld_based_route.yaml")]
        assert panel._route("1G") == [tmp_path / "local_start", tmp_path / "local_end"]
        reference_path = tmp_path / "reference.yaml"
        atomic_yaml(reference_path, {})
        atomic_yaml(panel._state_path("1G"), {"reference": str(reference_path)})
        panel.pass_number.set("1")
        panel.refresh()
        assert panel.rescan_button.instate(("disabled",))
        assert panel.run_button.instate(("disabled",))
        panel.pass_number.set("4")
        panel.refresh()
        assert panel.rescan_button.instate(("disabled",))
        for label in "CD":
            atomic_yaml(plate_weld.work_dir("1G") / f"scan_{label}.yaml", {})
        panel.pass_number.set("1")
        panel.refresh()
        assert panel.rescan_button.instate(("!disabled",))
        assert panel.run_button.instate(("disabled",))
        targets = {}
        for number, review in ((2, []), (3, ["비드 토우 확인"])):
            path = tmp_path / f"pass_{number}.yaml"
            pose = {"position_m": dict.fromkeys("xyz", 0.), "orientation_xyzw": dict.fromkeys("xyzw", 1.)}
            atomic_yaml(path, {"poses": {key: {"tcp_pose_world": pose} for key in ("weld_start", "weld_end")}})
            targets[number] = {
                "file": plate_weld.file_record(path), "review": review,
                "recipe": {"weld_current_raw": 190, "weld_voltage_raw": 245, "weld_tcp_speed_mm_s": 5.},
            }
        result = tmp_path / "result.yaml"
        atomic_yaml(result, {"passes": targets, "completed_pass": 1})
        atomic_yaml(panel._state_path("1G"), {"result": str(result)})
        panel.pass_number.set("")
        panel.refresh()
        assert panel.pass_number.get() == "2"
        assert [button.cget("text") for button in panel.endpoint_buttons] == [
            "P2 시작점으로 이동", "P2 끝점으로 이동",
        ]
        assert all(button.instate(("!disabled",)) for button in panel.endpoint_buttons)
        assert panel.weld_button.cget("text") == "P2 실용접 실행"
        assert panel.weld_button.instate(("!disabled",))
        atomic_yaml(result, {"passes": targets, "completed_pass": 0})
        panel.refresh()
        assert panel.weld_button.instate(("disabled",))
        assert all(button.instate(("!disabled",)) for button in panel.endpoint_buttons)
        assert panel.bevel_direction.get() == "-X"
        panel.bevel_direction.set("+X")
        panel._save_calibration_selection(None)
        assert all(button.instate(("disabled",)) for button in panel.endpoint_buttons)
        panel.pass_number.set("3")
        panel.refresh()
        assert all(button.instate(("disabled",)) for button in panel.endpoint_buttons)
        assert panel.weld_button.instate(("disabled",))
        panel.position.set("3G")
        panel.refresh()
        assert list(panel.pass_box["values"]) == ["1", "2", "3"]
        assert panel.bevel_direction.get() == "선택" and panel.reference_button.instate(("disabled",))
        panel.bevel_direction.set("-X")
        panel._save_calibration_selection(None)
        assert panel.reference_button.instate(("!disabled",))
        panel.position.set("1G")
        panel.refresh()
        assert panel.bevel_direction.get() == "+X"
        markers = {end: [.05, .2 * i, .55] for i, end in enumerate(plate_weld.ENDS)}
        square_markers = {end: [point[0] - .01, *point[1:]] for end, point in markers.items()}
        reference_doc = {"bevel_direction_world": "+X", "opening_landmarks_world_m": {
            "bevel_top": markers, "square_top": square_markers,
        }}
        atomic_yaml(reference_path, reference_doc)
        atomic_yaml(panel._state_path("1G"), {**panel.state, "reference": str(reference_path)})
        panel.refresh()
        assert len(panel.touch_buttons) == 2
        assert all(button.instate(("!disabled",)) for button in panel.touch_buttons.values())
        assert panel.fit_button.instate(("disabled",))
        pose = Pose()
        pose.orientation.w = 1.
        for end in plate_weld.ENDS:
            plate_weld.record_touch(reference_path, end, pose, landmark="square_top")
        panel.refresh()
        assert "0/2" in panel.state_text.get()
        assert panel.fit_button.instate(("disabled",))
        for i, end in enumerate(plate_weld.ENDS, 1):
            pose.position.x, pose.position.y, pose.position.z = square_markers[end]
            plate_weld.record_pass_touch(reference_path, 1, end, pose, pose, {})
            panel.refresh()
            assert f"{i}/2" in panel.state_text.get()
            assert panel.fit_button.instate(("!disabled",) if i == 2 else ("disabled",))
        panel.touch_pass.set("2")
        panel.refresh()
        assert "P2 터치 0/2" in panel.state_text.get()
        assert panel.fit_button.instate(("disabled",))
        panel.touch_basis.set("플랜지")
        panel._save_calibration_selection(None)
        assert panel.state["touch_basis"] == "플랜지" and panel.touch_basis.get() == "플랜지"
    finally:
        root.destroy()


@pytest.mark.parametrize("position, number, after_pass, outcome", [
    ("1G", 1, 0, "success"),
    ("3G", 2, 1, "success"),
    ("1G", 2, 0, "rescan"),
    ("3G", 2, 1, "fake arc"),
    ("1G", 1, 0, "cancel"),
    ("1G", 1, 0, "IK failed"),
    ("3G", 2, 1, "changed result"),
    ("3G", 2, 1, "stop"),
])
def test_plate_weld_starts_only_the_confirmed_scan_pass_after_ready_ik(
        tmp_path, monkeypatch, position, number, after_pass, outcome):
    import threading
    from construct_robot.gui import plate_weld_panel as gui

    def variable(value):
        return SimpleNamespace(get=lambda: value)

    folder = tmp_path / "passes"
    path = folder / f"pass_{number}.yaml"
    plane = {"normal_world": [0., 0., 1.] if position == "1G" else [0., 1., 0.],
             "transverse_vector_world": [1., 0., 0.]}
    atomic_yaml(path, {"weave_geometry": plane})
    recipe = {"weld_current_raw": 230, "weld_voltage_raw": 265, "weld_tcp_speed_mm_s": 7.,
              "weld_weave_enabled": True, "weave_axis": "world_y"}
    result = tmp_path / "result.yaml"
    atomic_yaml(result, {"completed_pass": after_pass, "passes": {number: {"recipe": recipe}}})
    monkeypatch.setenv("CONSTRUCT_PLATE_WELD_ROOT", str(tmp_path))
    state = {"result": str(result)}
    atomic_yaml(gui.PlateWeldPanel._state_path(position), state)
    monkeypatch.setattr(plate_weld, "checked_pass_file", lambda *a, **kw: path)
    section = object()
    monkeypatch.setattr(plate_weld, "pass_scan_geometry", lambda file: {"plate_section": section})

    queued, starts, confirmations, loaded, preview, status = [], [], [], [], [], []
    batch = {"status": "pending", "error": None}
    sequence = [{"type": "named_pose"}, {"type": "digital_weld", "command": "on"},
                {"type": "motion", "weld_scenario_stage": "weld_motion", "points": ("approved path",)},
                {"type": "digital_weld", "command": "off"}]

    def configure(steps, registered, current, selected):
        assert steps is sequence and registered is section
        assert (current, selected) == (position, number)
        return ("opening preview", "approved path")

    monkeypatch.setattr(plate_weld, "configure_plate_weld_approach", configure)

    def load(current, selected, target, settings):
        loaded.append((current, selected, target, settings))
        host.four_pass_loaded_folder = folder
        for name, value in settings.items():
            setattr(host, name, variable(value))
        host._tcp_ik_batch = batch
        return True

    def build(*, append, plate_geometry):
        assert not append and plate_geometry == plane
        assert batch["status"] == "ready"
        return sequence

    def confirm(title, message, **kwargs):
        confirmations.append((title, message))
        return outcome != "cancel"

    def execute(run_all, execute_requested, *, steps_override, confirmed, on_finished):
        assert run_all and execute_requested and confirmed
        assert steps_override is sequence and steps_override[0]["keep_moveit_collision_checking"]
        assert len(confirmations) == 1
        starts.append(on_finished)
        return True

    host = SimpleNamespace(
        root=SimpleNamespace(after=lambda _, action: queued.append(action)),
        fake_arc_enabled=variable(outcome == "fake arc"), hicomm_connected=True, hicomm_client=object(),
        fastech_connected=True, active_weld_feedback_session=None, hicomm_inching_direction=None,
        welding_position=position, sequence_stop_requested=False, build_sensed_weld_sequence=build,
        sequence_execution_preflight_error=lambda _: None, run_sequence=execute, show_path=variable(True),
        node=SimpleNamespace(publish_points=lambda points, visible: preview.append((points, visible))),
        stop_sequence=lambda: setattr(host, "sequence_stop_requested", True),
    )
    monkeypatch.setattr(gui.messagebox, "askyesno", confirm)
    panel = gui.PlateWeldPanel.__new__(gui.PlateWeldPanel)
    panel.host, panel.state = host, state
    panel.position, panel.pass_number, panel.bevel_direction = variable(position), variable(str(number)), variable("+X")
    panel.busy, panel.weld_state = False, None
    panel.cancelled = threading.Event()
    panel._other_work = lambda: None
    host.precision_sensing_test_panel = SimpleNamespace(_motion_blocker=lambda **kw: None)
    panel._sensor = lambda _: {"calib_file": "calibration.yaml"}
    panel._set_busy = lambda busy: setattr(panel, "busy", busy)
    panel._say = lambda message, failed=False: status.append((message, failed))
    panel._apply_pass = load

    panel.weld_pass()
    assert not starts and not confirmations and not preview
    if outcome in ("rescan", "fake arc"):
        assert not loaded and not panel.busy and status[-1][1]
        assert ("재스캔" if outcome == "rescan" else "FAKE ARC") in status[-1][0]
        return
    assert loaded == [(position, number, path, recipe)] and panel.busy and len(queued) == 1
    if outcome == "IK failed":
        batch.update(status="failed", error="IK failed")
    else:
        batch["status"] = "ready"
    if outcome == "changed result":
        atomic_yaml(result, {"different": True})
    queued.pop()()
    if outcome in ("cancel", "IK failed", "changed result"):
        assert not starts and not panel.busy
        assert len(confirmations) == (1 if outcome == "cancel" else 0)
        return
    assert len(starts) == 1 and panel.weld_state == "executing"
    assert preview == [(("opening preview", "approved path"), True)] and "230 A / 26.5 V / 7 mm/s" in confirmations[0][1]
    if outcome == "stop":
        panel.stop_pass_weld()
        assert host.sequence_stop_requested
    starts[0](outcome != "stop", "finished")
    assert not panel.busy and panel.weld_state is None
    assert ("실용접 중단" if outcome == "stop" else "실용접 완료") in status[-1][0]


@pytest.mark.parametrize("tracked", [False, True])
@pytest.mark.parametrize("completed", [1, 3, 4])
def test_rescan_button_uses_the_first_estimate_for_its_second_capture(tmp_path, monkeypatch, tracked, completed):
    from construct_robot.gui import plate_weld_panel as gui
    monkeypatch.setattr(plate_weld, "retain_initial_inference", lambda first, _root: first)
    monkeypatch.setattr(plate_weld, "save_initial_end_features", lambda *_: None)

    ref_path = tmp_path / "reference.yaml"
    prior, initial, correction = (tmp_path / name for name in ("prior", "initial", "correction"))
    ref = {"scan": {"folder": str(prior), "files": []}, "route": [], "weld_direction": "E->S"}
    atomic_yaml(ref_path, ref)
    fit = {"touches": [], "offsets_seam_m": {}}
    state = {"reference": str(ref_path), "fit": fit}
    if tracked:
        previous = tmp_path / "result.yaml"
        atomic_yaml(previous, {"reference": plate_weld.file_record(ref_path), "position": "1G",
                               "completed_pass": completed - 1, "passes": {k: {"recipe": {}} for k in (1, 2, 3, 4)}})
        state["result"] = str(previous)
    confirm = []
    next_result = tmp_path / "updated" / "result.yaml"
    failed_correction = tracked
    monkeypatch.setenv("CONSTRUCT_PLATE_WELD_ROOT", str(tmp_path))
    monkeypatch.setattr(gui.messagebox, "askyesno", lambda _title, prompt, **kw: confirm.append(prompt) or True)
    monkeypatch.setattr(plate_weld, "validate_reference", lambda *_: (ref, {}))
    monkeypatch.setattr(plate_weld, "fitted_upper_corner_transform", lambda *_: None)
    captured = []
    estimates = []

    def rescan(*args, **kw):
        captured.append((args, kw))
        capture = args[5]
        capture(f"after_p{completed}_initial", ["C", "D"], True)
        capture(f"after_p{completed}_correction", ["new C", "new D"], True)
        return next_result

    def estimate(_, scan, *, post_weld_reference, cap_pass, **kw):
        estimates.append((scan, post_weld_reference, cap_pass))
        if failed_correction and scan == correction:
            return {"status": "FAILED", "message": "correction capture not usable"}
        return {"status": "OK", "groove": {}}

    def save(current, state):
        path = gui.PlateWeldPanel._state_path(current)
        atomic_yaml(path, state)
        panel.state = plate_weld.read_yaml(path)

    monkeypatch.setattr(plate_weld, "run_rescan", rescan)
    monkeypatch.setattr(gui, "run_estimate", estimate)
    folders = iter((initial, correction))
    scan_metadata = []

    def capture_scan(**kw):
        scan_metadata.append(kw["extra_meta"])
        return {"status": "OK", "folder": next(folders)}

    direct = SimpleNamespace(run=capture_scan)
    sensing = SimpleNamespace(scan_speed_mm_s=SimpleNamespace(get=lambda: 12), _ensure_direct=lambda: direct,
                              _motion_blocker=lambda **kw: None)
    panel = SimpleNamespace(
        host=SimpleNamespace(root=None, velocity_percent=SimpleNamespace(get=lambda: 25), post=lambda *_: None),
        progress=SimpleNamespace(set=lambda _: None),
        position=SimpleNamespace(get=lambda: "1G"), pass_number=SimpleNamespace(get=lambda: str(completed), set=lambda _: None),
        length_mm=SimpleNamespace(get=lambda: "380"),
        bevel_direction=SimpleNamespace(get=lambda: "+X"), sensing=sensing, busy=False, state=state,
        cancelled=SimpleNamespace(clear=lambda: None, is_set=lambda: False),
        _check_cancel=lambda: None, _other_work=lambda: None,
        preview_layers=(None, None, SimpleNamespace(get=lambda: False)),
        _sensor=lambda _position: {"calib_file": "calibration.yaml"}, _conditions=lambda _position: "current recipes",
        _worker=lambda work, complete, **kw: complete(work()), _save=save,
        _say=lambda message, failed=False: pytest.fail(message) if failed else None,
    )
    panel._selected_fit = lambda: gui.PlateWeldPanel._selected_fit(panel)

    if tracked and completed == 3:
        messages = []
        with monkeypatch.context() as mismatch:
            mismatch.setattr(plate_weld, "validate_reference", lambda *_: (ref, {"specimen": {"weld_length_mm": 200.}}))
            mismatch.setattr(panel, "_say", lambda message, **_: messages.append(message))
            gui.PlateWeldPanel.start_scan(panel, after_pass=True)
        assert "380 mm 시편의 기준 스캔" in messages[0]
        assert not confirm and not captured and not scan_metadata
    if tracked:
        with pytest.raises(ValueError, match="correction capture not usable"):
            gui.PlateWeldPanel.start_scan(panel, after_pass=True)
        assert gui.PlateWeldPanel._record_path(panel, "result") is None
        assert panel.state["rescan_seed"] == str(previous)
        captured.clear()
        estimates.clear()
        folders = iter((initial, correction))
        failed_correction = False
    gui.PlateWeldPanel.start_scan(panel, after_pass=True)

    assert panel.state["result"] == str(next_result) and "rescan_seed" not in panel.state
    assert (f"P{completed}까지 용접이 완료된 시편에서 P{completed + 1}" if completed < 4 else "마지막 패스") in confirm[0]
    args, options = captured[0]
    assert args[3:5] == ("1G", completed)
    assert options["reference_fit"] == fit and options["bevel_direction"] == "+X"
    cap = 4 if completed >= 3 else None
    assert estimates == [(initial, prior, cap), (correction, initial, cap)]
    assert all(meta["weld_length_mm"] == 380. for meta in scan_metadata)
    if tracked:
        assert args[1] == previous and "conditions" not in options
    else:
        assert args[1] is None and options["conditions"] == ("current recipes" if completed < 4 else None)
        assert options["reference_path"] == ref_path


@pytest.mark.parametrize("position", ["1G", "3G"])
def test_p1_rescan_can_record_a_reference_without_touch_or_pre_weld_history(tmp_path, monkeypatch, position):
    from construct_robot.gui import plate_weld_panel as gui

    route = [tmp_path / f"scan_{label}.yaml" for label in "CD"]
    for path in route:
        path.write_text("teaching")
    captured = []
    saved = []
    estimates = []
    monkeypatch.setenv("CONSTRUCT_PLATE_WELD_ROOT", str(tmp_path))
    monkeypatch.setattr(gui.messagebox, "askyesno", lambda *args, **kw: True)
    monkeypatch.setattr(gui, "load_scan_pose", lambda path: path)
    monkeypatch.setattr(gui, "check_scan_line", lambda *args, **kw: None)
    monkeypatch.setattr(gui, "uphill_direction", lambda _scan: "S->E")

    def estimate(_, scan, *, post_weld_reference, post_weld_opening, cap_pass, **kw):
        estimates.append((scan, post_weld_reference, post_weld_opening, cap_pass))
        (scan / "hongik_estimate").mkdir()
        (scan / "hongik_estimate" / "estimate.json").write_text("{}")
        return {"status": "OK", "groove": {}}

    def run_reference(folder, paths, calib, current, direction, capture, **kw):
        assert (current, direction, kw["completed_pass"]) == (position, "S->E", 1)
        assert all(path.is_file() for path in paths)
        capture("after_p1_initial", paths, False)
        capture("after_p1_correction", paths, True)
        return folder / "reference.yaml"

    monkeypatch.setattr(gui, "run_estimate", estimate)
    monkeypatch.setattr(plate_weld, "run_reference", run_reference)
    evidence = []
    monkeypatch.setattr(plate_weld, "save_initial_end_features", lambda *args: evidence.append(args))
    selected = []
    scan_metadata = []

    def capture_scan(**kw):
        scan_metadata.append(kw["extra_meta"])
        path = Path(kw["sensor"]["out_root"]) / ("initial" if not captured else "correction")
        path.mkdir(parents=True)
        (path / "scan.npz").write_bytes(b"recording")
        (path / "scan.json").write_text(json.dumps(kw["extra_meta"]))
        captured.append(path)
        return {"status": "OK", "folder": path}

    direct = SimpleNamespace(run=capture_scan)
    sensing = SimpleNamespace(scan_speed_mm_s=SimpleNamespace(get=lambda: 12), _ensure_direct=lambda: direct,
                              _motion_blocker=lambda **kw: None, weld_direction=SimpleNamespace(get=lambda: "S->E"))
    panel = SimpleNamespace(
        host=SimpleNamespace(root=None, velocity_percent=SimpleNamespace(get=lambda: 25), post=lambda *_: None),
        progress=SimpleNamespace(set=lambda _: None), position=SimpleNamespace(get=lambda: position),
        pass_number=SimpleNamespace(get=lambda: "1", set=selected.append), touch_pass=SimpleNamespace(set=lambda _: None),
        length_mm=SimpleNamespace(get=lambda: "380"),
        bevel_direction=SimpleNamespace(get=lambda: "+X"), sensing=sensing, busy=False,
        state={"bevel_direction_world": "+X"},
        cancelled=SimpleNamespace(clear=lambda: None, is_set=lambda: False),
        _check_cancel=lambda: None, _other_work=lambda: None, _route=lambda _: route,
        preview_layers=(None, None, SimpleNamespace(get=lambda: False)),
        _sensor=lambda _: {"calib_file": "calibration.yaml"},
        _worker=lambda work, complete, **kw: complete(work()),
        _save=lambda current, state: saved.append((current, state)),
        _say=lambda message, failed=False: pytest.fail(message) if failed else None,
    )
    panel._selected_fit = lambda: gui.PlateWeldPanel._selected_fit(panel)
    gui.PlateWeldPanel.start_scan(panel, after_pass=True)
    assert [meta.get("weld_length_mm") for meta in scan_metadata] == [380. if position == "1G" else None] * 2
    initial, correction = captured
    retained = correction / "initial_inference" / initial.name if position == "1G" else initial
    assert estimates == [(initial, None, True, None), (correction, retained, False, None)]
    assert (correction / "scan.npz").is_file()
    if position == "1G":
        assert not initial.exists() and not (retained / "scan.npz").exists()
        assert (retained / "hongik_estimate" / "estimate.json").is_file()
        assert evidence == [(initial, retained, correction)]
    else:
        assert (initial / "scan.npz").is_file() and not evidence
    assert selected == ["1"]
    assert len(saved) == 1 and saved[0][0] == position
    assert set(saved[0][1]) == {"bevel_direction_world", "reference"}


@pytest.mark.parametrize("position, confirmed", [("1G", True), ("3G", False), ("3G", True)])
@pytest.mark.parametrize("with_reference", [False, True])
def test_pass_posture_previews_the_home_relative_rotation_when_a_reference_exists(
        tmp_path, monkeypatch, position, confirmed, with_reference):
    from construct_robot.gui import plate_weld_panel as gui

    orientations = {"1G": (0., 0., .6, .8), "3G": (.6, 0., 0., .8)}
    source = tmp_path / "posture.yaml"
    source.write_text("{}")
    axis, normal = np.eye(3)[[1, 2] if position == "1G" else [2, 1]]
    theta = np.radians(14.)
    frame = SeamFrame.from_estimate(axis, normal)
    across = frame.w
    placed = SeamFrame.from_estimate(np.cos(theta) * axis + np.sin(theta) * across, normal)
    reference = tmp_path / "reference.yaml"
    reference.write_text("{}")
    monkeypatch.setattr(plate_weld, "validate_reference", lambda *_: (
        {"weld_direction": "S->E"}, {"frame": placed, "ends": np.array([np.zeros(3), .2 * placed.u]), "bevel_sign_w": 1}))
    monkeypatch.setattr(plate_weld, "taught_postures", lambda selected, _: {
        2: {"source": source, "states": {
            state: {"orientation_xyzw": orientations[selected], "position_m": length * axis}
            for state, length in (("weld_start", 0.), ("weld_end", .2))}},
    })
    monkeypatch.setattr(gui.messagebox, "askyesno", lambda *a, **k: confirmed)
    tcp = Pose()
    tcp.position.x, tcp.position.y, tcp.position.z = .1, -.2, .5
    tcp.orientation.w = 1.
    joints = (0.,) * 6
    calls = []

    def run(step, execute):
        calls.append((step, execute))
        return True, "ok"

    panel = SimpleNamespace(
        busy=False, position=SimpleNamespace(get=lambda: position), _other_work=lambda: None,
        sensing=SimpleNamespace(_motion_blocker=lambda **_: None), _say=lambda *a, **k: None,
        _worker=lambda run, done: done(run()), _record_path=lambda _: str(reference) if with_reference else None,
        _sensor=lambda _: {"calib_file": "calibration.yaml"},
    )
    panel.host = SimpleNamespace(
        _keyboard_off_then=lambda *a: False, velocity_percent=SimpleNamespace(get=lambda: 20.), root=None,
        node=SimpleNamespace(
            capture_measured_teaching_snapshot=lambda *a: ((), joints, tcp, {}), run_sequence_cartesian_motion=run,
        ),
    )
    gui.PlateWeldPanel.move_teaching_posture(panel, 2, "goal")
    assert [execute for _, execute in calls] == ([False, True] if confirmed else [False])
    step = calls[0][0]
    for point in step["points"]:
        assert point.position == tcp.position
    expected = quat_matrix(orientations[position])
    if with_reference:
        expected = np.c_[placed.u, placed.w, placed.n] @ np.c_[frame.u, frame.w, frame.n].T @ expected
    actual = tuple(getattr(step["points"][-1].orientation, ax) for ax in "xyzw")
    np.testing.assert_allclose(quat_matrix(actual), expected, atol=1e-12)
    assert step["touch_guard"] and step["plate_p1_posture"] and step["reuse_approved_plan"]
    if confirmed:
        assert calls[1][0] is step


@pytest.mark.parametrize("position, number, end, outcome", [
    ("1G", 1, "start", "arrived"), ("1G", 2, "goal", "arrived"), ("1G", 3, "goal", "blocked"),
    ("1G", 4, "goal", "retract"), ("1G", 1, "start", "touch"), ("1G", 1, "goal", "invalid wait"),
    ("1G", 4, "start", "opening"), ("3G", 3, "goal", "opening"),
    ("1G", 4, "start", "opening touch before lip"), ("3G", 3, "goal", "opening touch on diagonal"),
    ("1G", 1, "start", "straight"), ("1G", 2, "goal", "straight"), ("1G", 3, "start", "straight touch"),
    ("3G", 2, "goal", "straight"), ("3G", 1, "goal", "straight blocked"),
])
def test_generated_pass_move_follows_its_own_end_wait_to_tcp_with_touch_guard(
        tmp_path, position, number, end, outcome):
    from construct_robot.core.scan_reference import aim_from_tcp

    names = tuple(f"right_manipulator_joint{i}" for i in range(1, 7))
    positions = (.1, .2, .3, .4, .5, .6)
    angle = np.radians(110.)
    travel = np.radians(30.)
    roll = quat_matrix((np.sin(angle / 2), 0., 0., np.cos(angle / 2)))
    yaw = quat_matrix((0., np.sin(travel / 2), 0., np.cos(travel / 2)))
    rotation = yaw @ roll
    orientation = dict(zip("xyzw", plate_weld.matrix_quat(rotation).tolist()))
    frame = SeamFrame.from_estimate([1., 0., 0.], [0., 1., 0.])
    geometry = {"frame": frame, "groove_depth_mm": 10.0}
    entry_height = .015
    wire_axis = -rotation[:, 2]
    retract_offset = wire_axis * (entry_height / wire_axis[1])
    entries = {}
    for x, pose_names in ((.1, ("weld_start", "weld_start_wait", "weld_wait")),
                          (.3, ("weld_end", "weld_goal_wait", "weld_finish"))):
        for pose_name, lift in zip(pose_names, (0., .005, .100), strict=True):
            along = x + (.019 if lift == .100 else .002 if lift == .005 else 0.)
            height = -.005 if lift == .005 and outcome == "invalid wait" else lift
            across = .501 if lift == .005 else .5
            entries[pose_name] = {
                "planning_group": plate_weld.GROUP,
                "joint_state": {"names": list(reversed(names)), "positions_rad": list(reversed(positions))},
                "tcp_pose_world": {"position_m": {"x": along, "y": height, "z": across},
                                   "orientation_xyzw": orientation if lift < .100 else
                                   {"x": 0., "y": 0., "z": 0., "w": 1.}},
            }
    path = tmp_path / f"pass_{number}.yaml"
    atomic_yaml(path, {"schema": "construct_robot_pass_teaching_v1", "pass": number, "poses": entries})
    straight = outcome.startswith("straight")
    if outcome.startswith(("opening", "straight")):
        target_x = .1 if end == "start" else .3
        tip = aim_from_tcp([target_x, 0., .5], list(orientation.values()), plate_weld.touch_wire())
        station = .003 if end == "start" else .197
        origin = tip - station * frame.u - .0006 * frame.w - .004 * frame.n
        square = np.vstack((origin, origin + .2 * frame.u))
        geometry["plate_section"] = plate_weld.plate_section_registration({
            "frame": frame, "ends": square + .005 * frame.w, "square_ends": square, "bevel_sign_w": 1,
            "weld_direction": "S->E", "root_gap_mm": 5., "specimen": {},
        })
    current = Pose()
    current.position.y, current.position.z = .2, .5
    for component, value in orientation.items():
        setattr(current.orientation, component, value)
    if outcome == "retract":
        current.position.x, current.position.y = .1, 0.
    calls = []

    def ik(step, tcp):
        assert step["plate_ik_seed"] == positions
        return positions

    def cartesian(step, execute):
        calls.append(("cartesian", execute, step))
        if step["path_kind"] == f"P{number} 이격":
            assert step["allow_initial_touch_motion"] and execute
            assert step["points"][-1].position.y == pytest.approx(.1)
            start = plate_weld.tcp_arrays(current)[0]
            path = np.array([plate_weld.tcp_arrays(point)[0] - start for point in step["points"]])
            mouth = int(np.argmin(np.linalg.norm(path - retract_offset, axis=1)))
            np.testing.assert_allclose(path[mouth], retract_offset, atol=1e-12)
            np.testing.assert_allclose(np.cross(path[:mouth + 1], wire_axis), 0., atol=1e-12)
            node.node_touch_input_states["right"] = False
        if outcome == "straight blocked" and step["path_kind"] == f"P{number} 목표점 접근":
            assert not execute
            return False, "blocked insertion preview"
        if "touch" in outcome and execute and step["path_kind"] == f"P{number} 목표점 접근":
            target = step["points"][-1]
            height = .008 if outcome == "opening touch before lip" else .002
            displacement = height * frame.n
            if outcome.startswith(("opening", "straight")):
                centre = geometry["plate_section"].nominal_opening_m / 2.
                displacement += min(1., height / (.011 if straight else .006)) * (centre - .0006) * frame.w
            node.touch_guard_edge_pose = plate_weld._offset_tcp(target, displacement)
            return False, "stopped by Fastech DI0"
        return (outcome != "blocked" or execute), "blocked preview"

    def named(step, execute):
        calls.append(("joint", execute, step))
        return True, "ok"

    node = SimpleNamespace(node_touch_input_states={"right": outcome == "retract"}, _closest_corrected_joint_target=ik,
                           capture_measured_teaching_snapshot=lambda *_: (names, positions, current, None),
                           run_sequence_named_pose=named, run_sequence_cartesian_motion=cartesian)

    def run():
        return plate_weld.move_pass_endpoint(node, path, number, end, .2, geometry, position=position,
                                             check_cancel=lambda: None, on_progress=lambda _: None)

    if outcome in ("blocked", "invalid wait"):
        failure = "blocked preview" if outcome == "blocked" else "GOAL WAIT"
        with pytest.raises((RuntimeError, ValueError), match=failure):
            run()
        assert [(kind, execute) for kind, execute, _ in calls] == ([("cartesian", False)] if outcome == "blocked" else [])
        return

    if outcome == "straight blocked":
        with pytest.raises(RuntimeError, match="blocked insertion preview"):
            run()
        assert [(kind, execute) for kind, execute, _ in calls] == [
            ("cartesian", False), ("joint", True), ("cartesian", True), ("cartesian", False),
        ]
        return

    if "touch" in outcome:
        phase = {"opening touch before lip": "홈 입구 도달 전 · ",
                 "opening touch on diagonal": "홈 입구 이후 사선 접근 · ",
                 "straight touch": "개구부 위에서 직선 접근 · "}.get(outcome, "")
        height = 8 if outcome == "opening touch before lip" else 2
        with pytest.raises(RuntimeError, match=rf"stopped by Fastech DI0.*{phase}.*\+{height}\.0"):
            run()
    else:
        assert run() == "도착"
    if outcome == "retract":
        assert calls.pop(1)[2]["path_kind"] == f"P{number} 이격"
    expected_stages = [
        ("cartesian", False), ("joint", True), ("cartesian", True),
    ]
    if straight:
        expected_stages.extend([("cartesian", False), ("cartesian", True)])
    assert [(kind, execute) for kind, execute, _ in calls] == expected_stages
    preview, wait, executed = [step for _, _, step in calls[:3]]
    assert executed is preview and preview["touch_guard"] and preview["reuse_approved_plan"]
    assert preview["plate_joint_path"] and wait["plate_joint_path"] and wait["touch_guard"]
    assert preview["points"][0] == wait["tcp_pose"]
    assert wait["tcp_pose"].orientation == preview["points"][-1].orientation
    assert wait["tcp_pose"].position.y == pytest.approx(.1)
    if straight:
        section = geometry["plate_section"]
        # 1G P2 (a wall fillet next to the square wall): the wait 1 mm toward the bevel, one line to the target
        bias = plate_weld.PLATE_WALL_APPROACH_BEVEL_BIAS_M if (position, number) == ("1G", 2) else 0.
        centre = section.world([[station, section.nominal_opening_m / 2. + bias, .015]])[0]
        above = aim_from_tcp(*plate_weld.tcp_arrays(preview["points"][-1]), plate_weld.touch_wire())
        np.testing.assert_allclose(above, centre, atol=1e-12)
        assert preview["points"][-1].position.y == pytest.approx(.011)
        insertion = calls[3][2]
        assert insertion is calls[4][2]
        np.testing.assert_allclose(plate_weld.tcp_arrays(insertion["points"][0])[0],
                                   plate_weld.tcp_arrays(preview["points"][-1])[0], atol=1e-12)
        assert insertion["tcp_speed_m_s"] == .002 and insertion["touch_guard"] and insertion["collision_checking"]
        assert insertion["reuse_approved_plan"] and insertion["plate_groove_entry"]
        tip_points = np.array([aim_from_tcp(*plate_weld.tcp_arrays(pose), plate_weld.touch_wire())
                               for pose in insertion["points"]])
        np.testing.assert_allclose(tip_points[-1], tip, atol=1e-12)
        np.testing.assert_allclose(np.cross(tip_points - tip, centre - tip), 0., atol=1e-12)
        assert np.all(np.diff(tip_points, axis=0) @ frame.n < 0.)
        assert all(point.orientation == insertion["points"][-1].orientation for point in insertion["points"])
        return
    assert preview["points"][-1].position.x == pytest.approx(.1 if end == "start" else .3)
    assert preview["points"][-1].position.y == 0.
    root = plate_weld.tcp_arrays(preview["points"][-1])[0]
    offsets = np.array([plate_weld.tcp_arrays(point)[0] - root for point in preview["points"]])
    if outcome.startswith("opening"):
        section = geometry["plate_section"]
        tip_points = np.asarray([aim_from_tcp(*plate_weld.tcp_arrays(pose), plate_weld.touch_wire())
                                 for pose in preview["points"]])
        mouth = section.world([[station, section.nominal_opening_m / 2., .010]])[0]
        wait_tip = mouth + .005 * frame.n
        i = int(np.argmin(np.linalg.norm(tip_points - wait_tip, axis=1)))
        j = int(np.argmin(np.linalg.norm(tip_points - mouth, axis=1)))
        assert 0 < i < j < len(tip_points) - 2
        np.testing.assert_allclose(tip_points[[i, j, -1]], [wait_tip, mouth, tip], atol=1e-12)
        np.testing.assert_allclose(np.cross(tip_points[j:] - tip, mouth - tip), 0., atol=1e-12)
        assert np.all(np.diff(tip_points[j:], axis=0) @ frame.n < 0.)
        assert np.all(np.diff(tip_points[j:], axis=0) @ frame.w < 0.)
        assert preview["plate_groove_entry"] and preview["collision_checking"]
        return
    end_wait_offset = np.array([.002, .005, .001])
    via = int(np.argmin(np.linalg.norm(offsets - end_wait_offset, axis=1)))
    np.testing.assert_allclose(offsets[0], [.019, .100, 0.], atol=1e-12)
    np.testing.assert_allclose(offsets[via], end_wait_offset, atol=1e-12)
    np.testing.assert_allclose(np.cross(offsets[via:], end_wait_offset), 0., atol=1e-12)
    assert all(point.orientation == preview["points"][-1].orientation for point in preview["points"][via:])


def test_endpoint_geometry_follows_each_pass_scan_and_checks_its_digest(tmp_path):
    scans = {}
    for number in (1, 2):
        scan = tmp_path / f"scan_for_{number}"
        estimate = scan / "hongik_estimate" / "estimate.json"
        estimate.parent.mkdir(parents=True)
        estimate.write_text(json.dumps({
            "u": [1., 0., 0.], "n_plate": [0., 0., 1.],
            "ends": {"S": {"point_m": [0., 0., 0.]}, "E": {"point_m": [.2, 0., 0.]}},
            "groove": {"depth_mm": 10. - number},
        }))
        path = tmp_path / f"pass_{number}.yaml"
        atomic_yaml(path, {"generated_from": {"scan": str(scan),
                                             "estimate_sha256": plate_weld.file_record(estimate)["sha256"]}})
        scans[number] = path, estimate
    for number, (path, _) in scans.items():
        assert plate_weld.pass_scan_geometry(path)["groove_depth_mm"] == 10. - number
    path, estimate = scans[2]
    estimate.write_text("{}")
    with pytest.raises(ValueError, match="스캔 추정 파일이 변경"):
        plate_weld.pass_scan_geometry(path)


@pytest.mark.parametrize("position, number, bevel_side, height, direct", [
    ("1G", 1, -1, .0043, True), ("3G", 2, 1, .0056, True),
    ("1G", 4, 1, .011, False), ("3G", 3, -1, .008, False),
])
@pytest.mark.parametrize("traverse", [False, True])
def test_registered_plate_weld_and_endpoint_use_the_same_opening(position, number, bevel_side, height, direct, traverse):
    from construct_robot.application.scan_start_touch import configure_start_touch, register_touch_height, start_touch_policy
    from construct_robot.application.weld_sequence_builder import WeldEndpoints, build_weld_scenario
    from construct_robot.core.scan_reference import aim_from_tcp, tcp_from_aim
    from construct_robot.core.sequence_model import validate_managed_weld_sequence
    from test_weld_sequence_builder import MOTION, scenario, stored

    normal = [.02, 0., 1.] if position == "1G" else [.02, 1., 0.]
    axis = [0., 1., 0.] if position == "1G" else [0., 0., 1.]
    frame = SeamFrame.from_estimate(axis, normal)
    square = np.vstack(([.1, -.9, .6], np.array([.1, -.9, .6]) + .2 * frame.u))
    section = plate_weld.plate_section_registration({"frame": frame, "ends": square + .005 * bevel_side * frame.w,
                                                    "square_ends": square, "bevel_sign_w": bevel_side,
                                                    "weld_direction": "S->E", "root_gap_mm": 5., "specimen": {}})
    wire = plate_weld.touch_wire()
    q = plate_weld.matrix_quat(np.c_[frame.u, -frame.w, -frame.n])

    def at(station, across, depth):
        tip = section.world([[station, across, depth]])[0]
        tcp = Pose()
        tcp.position.x, tcp.position.y, tcp.position.z = tcp_from_aim(tip, q, wire)
        tcp.orientation.x, tcp.orientation.y, tcp.orientation.z, tcp.orientation.w = q
        return tcp

    start, goal = at(.003, .0006, height), at(.197, .0006, height)
    # Saved legacy WAITs may still sit beside the wall. They supply teaching and IK seeds.
    old_waits = [stored(at(station, .0025, height + .005)) for station in (.003, .197)]
    endpoints = WeldEndpoints(old_waits[0], False, start, "start", "START", goal, "goal", "GOAL")
    steps = build_weld_scenario(scenario(endpoints=endpoints, weld_wait=stored(at(.003, .0025, .100)),
                                         goal_wait=old_waits[1], finish=stored(at(.197, .0025, .100)),
                                         approach_mode="taught_wait"), MOTION).steps
    if traverse:
        configure_start_touch(steps, start_touch_policy(position, plate_normal_world=frame.n))
    preview = plate_weld.configure_plate_weld_approach(steps, section, position, number)
    validate_managed_weld_sequence(steps, require_complete=True)
    assert steps[0]["type"] == "digital_output" and steps[0]["port"] == 0 and steps[0]["value"] is True
    assert steps[0]["parallel_slot"] < steps[1]["parallel_slot"]
    stages = {step.get("weld_scenario_stage"): step for step in steps}
    contact, wait = stages["start_contact"], stages["start_wait"]
    assert "start_safe" not in stages and wait["touch_guard"] and contact["touch_guard"]
    assert stages["touch_output_off"]["parallel_slot"] < stages["arc_on"]["parallel_slot"]
    assert stages["weld_motion"]["points"][0] == start and stages["weld_motion"]["points"][-1] == goal
    entry = plate_weld.groove_approach(section, start, direct_from_wait=direct)
    assert wait["points"][-1] == entry.wait == preview[1]
    expected_wait = at(.003, section.nominal_opening_m / 2, max(height, .010) + .005)
    np.testing.assert_allclose(plate_weld.tcp_arrays(entry.wait)[0], plate_weld.tcp_arrays(expected_wait)[0], atol=1e-12)
    assert entry.wait.orientation == start.orientation
    if height < .010 and not direct:
        lip, = entry.opening
        expected_lip = at(.003, section.nominal_opening_m / 2, .010)
        np.testing.assert_allclose(plate_weld.tcp_arrays(lip)[0], plate_weld.tcp_arrays(expected_lip)[0], atol=1e-12)
        assert lip in contact["points"]
    else:
        assert not entry.opening
    if traverse:
        assert contact["points"][-2] == entry.normal_entry
        assert contact["start_touch_via"] == entry.opening
        if direct:
            assert contact["start_touch_approach_speed_m_s"] == .002 and not contact["start_touch_via"]
        clearance = contact["start_touch_probe"]["approach_clearance_m"]
        assert clearance == pytest.approx((.010 - height) / 2 if height < .010 else .005)
        shift = aim_from_tcp(*plate_weld.tcp_arrays(contact["points"][-2]), wire) - aim_from_tcp(*plate_weld.tcp_arrays(start), wire)
        np.testing.assert_allclose(shift, clearance * frame.n, atol=1e-12)
        egress = copy.deepcopy(stages["goal_wait"]["points"])
        contact["start_touch_result"] = {"delta_world_m": (.001 * frame.n).tolist()}
        register_touch_height(steps, contact)
        assert stages["goal_wait"]["points"] == egress
    else:
        assert contact["points"] == (entry.wait, *entry.opening, start)
        assert contact["tcp_speed_m_s"] == (.002 if direct else .004)
        assert not contact["continue_after_touch"]
        contact["continue_after_touch"] = True
        with pytest.raises(ValueError, match="must stop on any contact"):
            validate_managed_weld_sequence(steps, require_complete=True)


def test_pass_preview_uses_the_wire_tip_of_the_validated_motion_targets(tmp_path, monkeypatch):
    result, calib = {}, tmp_path / "calib.yaml"
    pass_path, scan_path = tmp_path / "pass_2.yaml", tmp_path / "scan"
    normal = np.array([0., 1., 0.])
    reference = {"target_review_required": []}
    for end, y, q in (("start", -1.6, (0., 1., 0., 0.)), ("goal", -1.4, (0., .707107, 0., .707107))):
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = .1, y, .55
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = q
        reference[end] = pose

    def checked(current, calibration, position, number, *, bevel_direction):
        assert (current, calibration, position, number, bevel_direction) == (result, calib, "3G", 2, "+X")
        return pass_path

    monkeypatch.setattr(plate_weld, "checked_pass_file", checked)
    monkeypatch.setattr(plate_weld, "read_pass_teaching_reference", lambda *_: reference)
    monkeypatch.setattr(plate_weld, "pass_scan_geometry", lambda _, **kw: {"scan": scan_path, "frame": SimpleNamespace(n=normal)})
    atomic_yaml(pass_path, {"generated_from": {"plate_touch_offsets_seam_m": {"start": [0., 0., 0.], "goal": [0., 0., 0.]}}})
    preview = plate_weld.pass_preview(result, calib, "3G", 2, bevel_direction="+X")
    assert preview.scan == scan_path
    assert preview.offsets["goal"] == [0., 0., 0.]
    np.testing.assert_allclose(preview.wire_points, [[.1, -1.6, .532], [.118, -1.4, .55]], atol=1e-10)
    np.testing.assert_array_equal(preview.geometry["frame"].n, normal)


def test_1g_p2_wall_fillet_touch_searches_on_one_line_from_a_bevel_side_wait():
    """Operator 2026-11-29: the P2 start touch hit the square wall above the target (entry 2.7 mm above it, 0.5 mm from
    the wall). The wait moves 1 mm toward the bevel and the entry, the touch search and the target are on one line."""
    from types import SimpleNamespace
    from construct_robot.application.plate_preview_geometry import plate_section_registration  # noqa: F401
    axes = np.eye(3)[:, 1:]                                   # across (toward the bevel) = +Y, plate normal = +Z
    section = SimpleNamespace(corrected=np.array([[0., 0., 0.], [.38, 0., 0.]]), length=.38, section_axes=axes,
                              nominal_depth_m=.01, nominal_opening_m=.0108,
                              world=lambda local: np.array([[s, a, h] for s, a, h in local]))
    target = Pose()
    target.orientation.w = 1.
    tip = np.array([.1, .0011, .0046])
    target.position.x, target.position.y, target.position.z = (tip - plate_weld.touch_wire()).tolist()
    entry = plate_weld.groove_approach(section, target, direct_from_wait=True, wall_fillet=True)
    wait_tip = plate_weld.aim_from_tcp(*plate_weld.tcp_arrays(entry.wait), plate_weld.touch_wire())
    entry_tip = plate_weld.aim_from_tcp(*plate_weld.tcp_arrays(entry.normal_entry), plate_weld.touch_wire())
    assert wait_tip[1] == pytest.approx(.0054 + plate_weld.PLATE_WALL_APPROACH_BEVEL_BIAS_M)
    line = (wait_tip - tip) / np.linalg.norm(wait_tip - tip)
    np.testing.assert_allclose(entry.search_up, line, atol=1e-12)
    np.testing.assert_allclose(np.cross(entry_tip - tip, line), 0., atol=1e-12)          # the entry is on the line
    assert entry_tip[2] - tip[2] == pytest.approx(entry.probe_clearance_m)              # same height above the target
    assert entry_tip[1] > tip[1] + .001                                                 # farther from the wall
    plain = plate_weld.groove_approach(section, target, direct_from_wait=True)
    assert plain.search_up is None                                                      # other passes unchanged


def test_failed_initial_scans_are_kept_for_diagnosis(tmp_path):
    shm = tmp_path / "shm"
    for k in range(5):
        scan = shm / f"2026112{k}-000000_scan"
        scan.mkdir(parents=True)
        (scan / "scan.json").write_text("{}")
    root = tmp_path / "1g"
    kept = [plate_weld.keep_failed_initial_scans(shm, root) for _ in range(4)]
    assert all(k is not None for k in kept) and not kept[0].exists()                      # the oldest pruned
    assert all((k / "20261124-000000_scan" / "scan.json").is_file() for k in kept[1:])
    assert len(list((root / plate_weld.FAILED_INITIAL_DIR).iterdir())) == plate_weld.FAILED_INITIAL_KEEP
    assert plate_weld.keep_failed_initial_scans(tmp_path / "missing", root) is None
    assert plate_weld.keep_failed_initial_scans(None, root) is None
