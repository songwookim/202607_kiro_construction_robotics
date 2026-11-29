"""KIRO estimate: writes the estimate layout the pipeline reads (P1 = corner 1, passes 2.. = Hongik template)."""

import json

import numpy as np
import pytest
import yaml

from construct_robot.application import kiro_estimate as ke
from construct_robot.application import scan_correction as sc
from construct_robot.application.direct_scan import check_scan_coverage, run_estimate
from test_groove_estimate import synthetic_scan

TEMPLATE = {"format_version": 1, "source_scan": "hongik", "tcp_to_aim_m": 0.0212, "bevel_sign_w": -1,
            "passes": {k: {e: {"aim_rel_seam_m": rel, "orientation_xyzw": [1.0, 0.0, 0.0, 0.0]} for e in ("start", "goal")}
                       for k, rel in ((1, [0, 0, 0]), (2, [0, 0.0049, 0.0041]), (3, [0, 0.0004, 0.0084]), (4, [0, -0.0004, 0.0112]))}}


@pytest.fixture
def scan(tmp_path, monkeypatch):
    P, fi, o = synthetic_scan(skew_deg=0.0)
    T = np.repeat(np.eye(4)[None], len(o), axis=0)
    T[:, :3, 3] = o
    d = tmp_path / "x_scan"
    d.mkdir()
    np.savez(d / "scan.npz", points_world_m=P.astype(np.float32), points_frame_index=fi, T_world_optical=T,
             stamp_ns=np.arange(len(o)), x_mm=np.zeros((len(o), 1)), z_mm=np.zeros((len(o), 1)))
    (d / "scan.json").write_text(json.dumps({"status": "OK"}))
    calib = tmp_path / "calib.yaml"
    calib.write_text("parent_frame: laser_link\nxyz: [0, 0, 0]\nrpy: [0, 0, 0]\n")
    monkeypatch.setattr(sc, "TCP_TO_WIRE_TIP_M", None)
    from construct_robot.application import tcp_calibration
    monkeypatch.setattr(tcp_calibration, "load_offset", lambda path=None: None)
    return d, calib


@pytest.mark.parametrize("check_coverage", [False, True])
def test_kiro_estimate_writes_a_pipeline_compatible_estimate(scan, check_coverage):
    d, calib = scan
    report = ke.run_kiro_estimate(d, calib_path=calib, template=TEMPLATE, log=lambda t: None,
                                  check_coverage=check_coverage)
    assert report["status"] == "OK" and report["estimator"] == "kiro"
    assert ("coverage" in report["timings_s"]) == check_coverage
    est = json.loads((d / "hongik_estimate" / "estimate.json").read_text())
    assert est["estimator"] == "kiro" and est["bevel_sign_w"] == -1
    detail = sc.load_estimate_detail(d)
    assert [r["k"] for r in detail["passes"]] == [1, 2, 3, 4]
    p1, p4 = detail["passes"][0], detail["passes"][3]
    # E -> S: start = the E end (along 200), goal = S (along 0); root on corner 1 (lateral -2.5 mm, bottom 0.56 m)
    assert p1["aim_start"][1] == pytest.approx(-1.5 - 0.200, abs=0.002)
    assert p1["aim_goal"][1] == pytest.approx(-1.5, abs=0.002)
    assert p1["aim_start"][0] == pytest.approx(-0.0025, abs=0.0005) and p1["aim_start"][2] == pytest.approx(0.56, abs=0.0005)
    np.testing.assert_allclose(detail["frame"].to_local(p4["aim_goal"] - p1["aim_goal"]), [0, -0.0004, 0.0112], atol=1e-6)


@pytest.mark.parametrize("start,end,missing", [(-110., 325., None), (10., 325., "starts"), (-110., 190., "ends")])
def test_bare_1g_plate_above_a_level_table(scan, start, end, missing):
    directory, calib = scan
    points, index, origins = synthetic_scan(start=start, end=end)
    # The table contributes the strongest height bin. Only the specimen rises along the scan.
    station = -(points[:, 1] + 1.5)
    on_specimen = (station >= 0.) & (station <= 0.200)
    points[on_specimen, 2] += 0.04 * station[on_specimen]
    optical = np.repeat(np.eye(4)[None], len(origins), axis=0)
    optical[:, :3, 3] = origins
    np.savez(directory / "scan.npz", points_world_m=points, points_frame_index=index, T_world_optical=optical)
    (directory / "scan.json").write_text(json.dumps({"task": "1G", "purpose": "plate_reference_initial"}))
    covered, detail = check_scan_coverage(directory)
    if missing:
        assert not covered and f"scan {missing} on the plate" in detail
        with pytest.raises(ke.GrooveEstimateError, match=f"scan {missing} on the plate"):
            ke.run_kiro_estimate(directory, calib_path=calib, template=TEMPLATE, check_coverage=True)
    else:
        assert covered and min(detail.values()) > 100.
        report = ke.run_kiro_estimate(directory, calib_path=calib, template=TEMPLATE, check_coverage=True,
                                      bevel_direction="-X", weld_direction="S->E")
        assert report["groove"]["length_scanned_mm"] == pytest.approx(200., abs=1.)
        assert report["groove"]["depth_mm"] == pytest.approx(10., abs=.3)
        assert report["groove"]["bevel_side"] == "left"
        corners = ke.measured_opening_landmarks(directory, "-X")
        for ends in corners.values():
            assert ends["start"][2] == pytest.approx(.570, abs=.001)
            assert ends["goal"][2] == pytest.approx(.578, abs=.001)


@pytest.mark.parametrize("standing, cap_pass, prior_measurement", [
    (False, None, "opening"), (True, None, "opening"), (False, 4, "opening"), (True, 3, "opening"),
    (False, None, "root_gap"), (True, None, "root_gap"), (False, None, None), (True, None, None),
])
def test_post_weld_estimate_uses_the_observed_feature_for_the_next_pass(
        tmp_path, scan, standing, cap_pass, prior_measurement, monkeypatch):
    from test_groove_estimate_model import _scan
    from test_surface_band_estimate import cloud

    destination, calib = scan
    points, index, _origins, truth, optical = _scan(fill_depth=.8)
    if cap_pass is not None:
        points, index, _origins, truth = cloud()
    u, n, bevel = truth["u"], np.array([0., 1., 0.]), truth["w"]
    if not standing:
        rotation = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
        points = points @ rotation.T
        optical[:, :3, :] = rotation @ optical[:, :3, :]
        u, n, bevel = (rotation @ axis for axis in (u, n, bevel))
    np.savez(destination / "scan.npz", points_world_m=points, points_frame_index=index, T_world_optical=optical)
    opening = 5.0 + 10.0 * np.tan(np.radians(30.0))
    history = prior_measurement is not None
    if history:
        prior = tmp_path / "pre_weld_scan"
        out = prior / "hongik_estimate"
        out.mkdir(parents=True)
        prior_groove = {"root_gap_mm": 7.0} if prior_measurement == "root_gap" else {"opening_mm": opening + 3.0}
        (out / "estimate.json").write_text(json.dumps({
            "bevel_sign_w": 1, "u": u.tolist(), "n_plate": n.tolist(),
            "groove": prior_groove, "specimen": {"weld_length_mm": 200.0, "root_gap_mm": 5.0,
                                               "thickness_mm": 10.0, "bevel_angle_deg": 30.0},
        }))
        options = {"post_weld_reference": prior}
    else:
        options = {"post_weld_opening": True, "bevel_direction": "+X" if bevel[0] > 0 else "-X"}
    spec, tol, job = ke.specimen_spec()
    design_gap = 5.0 if history else 6.4
    monkeypatch.setattr(ke, "specimen_spec", lambda: ({**spec, "root_gap_mm": 6.4}, tol, job))
    result = ke.run_kiro_estimate(destination, calib_path=calib, template=TEMPLATE, log=lambda _: None,
                                  check_coverage=True, cap_pass=cap_pass, **options)
    groove = result["groove"]
    if cap_pass is None:
        assert groove["method"] == "specimen model"
        assert groove["post_weld_feature"] == "opening_edges"
        assert groove["section_source"] == "specimen_design"
        assert groove["opening_mm"] == pytest.approx(opening + design_gap - 5.0)
    else:
        assert groove["post_weld_feature"] == "bead_edges"
        assert groove["allowed_passes"] == [cap_pass]
        aim, info = ke.cap_aim_3g(destination, "start", points[0], points)
        assert np.isfinite(aim).all()
        assert info["alignment_source"] == "measured_bead_edges"
    assert groove["bevel_side_source"] == ("reference" if history else "locked_reference")
    assert ("post_weld_reference_scan" in groove) == history
    assert groove["root_gap_mm"] == design_gap
    assert next(row for row in result["qc"] if row["name"] == "root_gap_mm")["measured"] is None
    np.testing.assert_allclose(groove["bevel_world"], bevel, atol=.002)
    assert groove["length_scanned_mm"] == pytest.approx(200., abs=1.)


@pytest.mark.parametrize("lock", [False, True])
def test_post_weld_bevel_lock_uses_the_pre_weld_side(tmp_path, lock):
    from test_groove_estimate_model import SPEC, _scan

    points, index, _origins, truth, optical = _scan(fill_depth=5.0)
    prior = tmp_path / "prior"
    out = prior / "hongik_estimate"
    out.mkdir(parents=True)
    (out / "estimate.json").write_text(json.dumps({"u": truth["u"].tolist(), "n_plate": [0., 1., 0.],
                                                   "bevel_sign_w": -1}))
    report = ke.estimate_post_weld(points, index, optical, SPEC, np.array([0., 1., 0.]), prior, log=lambda _: None,
                                   locked_bevel_world=-truth["w"] if lock else None)
    assert report["bevel_side_source"] == ("locked_reference" if lock else "groove wall")
    assert report["bevel_side_conflict"] is lock
    assert report["bevel_world"] @ truth["w"] == pytest.approx(-1. if lock else 1., abs=.01)
    if not lock:
        np.testing.assert_allclose(report["corner1_S"], truth["S"], atol=.001)


@pytest.mark.parametrize("observed", ["bevel_top", "square_top"])
def test_design_projected_endpoints_cannot_become_new_touch_landmarks(tmp_path, observed):
    folder = tmp_path / ke.ESTIMATE_DIR
    folder.mkdir()
    corners = {key: {"S": [0., 0., 0.], "E": [0., -.2, 0.]} for key in ("square_top", "bevel_top")}
    sources = {key: "exposed_face" if key == observed else "specimen_design" for key in corners}
    (folder / "estimate.json").write_text(json.dumps({
        "estimator": "kiro", "u": [0., -1., 0.], "n_plate": [0., 0., 1.], "bevel_sign_w": -1,
        "weld_direction": "E->S", "groove": {"opening_landmarks_world_m": corners, "landmark_sources": sources},
    }))
    if observed == "bevel_top":
        with pytest.raises(ValueError, match="수직벽 터치 기준"):
            ke.measured_opening_landmarks(tmp_path, "-X")
    else:
        landmarks = ke.measured_opening_landmarks(tmp_path, "-X")
        assert list(landmarks) == ["square_top"] and landmarks["square_top"]["start"] == corners[observed]["E"]


@pytest.mark.parametrize("position,stage,enabled", [
    ("1G", "plate_after_p2_initial", True), ("1G", "plate_after_p2_correction", True),
    ("1G", "plate_after_p1_correction", False), ("3G", "plate_after_p2_initial", False),
])
def test_exposed_lip_recovery_is_scoped_to_flat_plate_p3_preparation(scan, monkeypatch, position, stage, enabled):
    directory, calib = scan
    (directory / "scan.json").write_text(json.dumps({"task": position, "purpose": stage}))

    class ReachedPostWeldFit(Exception):
        pass

    def check_mode(*args, recover_exposed_lip, **kwargs):
        assert recover_exposed_lip is enabled
        raise ReachedPostWeldFit

    monkeypatch.setattr(ke, "estimate_post_weld", check_mode)
    with pytest.raises(ReachedPostWeldFit):
        ke.run_kiro_estimate(directory, calib_path=calib, post_weld_opening=True, bevel_direction="-X")


@pytest.mark.parametrize("source", ["reference", "gui_selection"])
def test_pre_weld_1g_uses_the_requested_bevel_direction(scan, source):
    destination, calib = scan
    ke.run_kiro_estimate(destination, calib_path=calib, template=TEMPLATE, log=lambda _: None)
    prior = destination.parent / "prior"
    out = prior / "hongik_estimate"
    out.mkdir(parents=True)
    initial = json.loads((destination / "hongik_estimate" / "estimate.json").read_text())
    (out / "estimate.json").write_text(json.dumps(initial))
    settings = {"bevel_reference": prior} if source == "reference" else {"bevel_direction": "-X"}
    result = ke.run_kiro_estimate(destination, calib_path=calib, template=TEMPLATE, log=lambda _: None, **settings)
    assert result["groove"]["bevel_side_source"] == "locked_reference"
    if source == "reference":
        assert result["groove"]["bevel_reference_scan"] == str(prior)
    else:
        assert result["groove"]["bevel_direction_world"] == "-X"
    assert result["groove"]["bevel_side"] == initial["groove"]["bevel_side"]


@pytest.mark.parametrize("cap, end, height_error, expected_shift", [
    (False, "start", 0.0004, 0.0004), (False, "goal", -0.0015, -0.001),
    (True, "start", 0.0014, 0.001), (False, "goal", 0.004, 0.0),
])
def test_rescan_trims_only_the_normal_of_the_nominal_target(tmp_path, cap, end, height_error, expected_shift):
    out = tmp_path / ke.ESTIMATE_DIR
    out.mkdir()
    est = {"estimator": "kiro", "u": [0., 0., 1.], "n_plate": [0., 1., 0.], "bevel_sign_w": -1,
           "weld_direction": "S->E", "corner2": {"S": [0., -.8, .6], "E": [0., -.8, .8]},
           "groove": {"depth_mm": 10., "root_gap_mm": 5.}}
    (out / "estimate.json").write_text(json.dumps(est))
    wall, u, w, n, inward, _ = ke._groove_end_frame(est, end)
    along = np.repeat([.005, .01, .015, .02], 10)
    surface = .010 if cap else .005
    nominal = wall + .001 * u * inward + .001 * w + (surface + (.001 if cap else 0.0)) * n
    points = wall + np.outer(along, u * inward) + .001 * w + (surface + height_error) * n

    adjusted, info = ke.adjust_plate_aim_to_bead(tmp_path, end, nominal, points, cap=cap)

    np.testing.assert_allclose(adjusted - nominal, n * expected_shift, atol=1e-10)
    assert info["normal_shift_mm"] == pytest.approx(expected_shift * 1e3)
    assert yaml.safe_load(yaml.safe_dump(info)) == info


@pytest.mark.parametrize("normal, along", [([0., 0., 1.], [0., -1., 0.]), ([0., 1., 0.], [0., 0., 1.])])
@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("observation", ["pre-weld", "at-tip", "interior-only", "wall-offset"])
def test_flat_p2_fits_inside_both_plates_and_samples_each_end(tmp_path, normal, along, side, observation):
    from construct_robot.core.scan_reference import matrix_quat

    n, u = np.asarray(normal), np.asarray(along)
    w = side * np.cross(n, u)
    root = np.array([-.1, -1.6, .8])
    other = root + .2 * u
    square_top = root - .0041 * w + .0103 * n
    bevel_top = square_top + .010 * w
    estimate = {
        "estimator": "kiro", "weld_direction": "E->S", "u": along, "n_plate": normal, "bevel_sign_w": side,
        "ends": {"S": {"point_m": root.tolist()}, "E": {"point_m": other.tolist()}},
        "groove": {"root_gap_mm": 4.1, "depth_mm": 10.0, "end_correction_mm": 1.6,
                   "opening_landmarks_world_m": {"square_top": {
                       "S": square_top.tolist(), "E": (square_top + .2 * u).tolist()},
                       "bevel_top": {"S": (bevel_top + .0012 * u).tolist(),
                                     "E": (bevel_top + .1982 * u).tolist()}}},
    }
    folder = tmp_path / ke.ESTIMATE_DIR
    folder.mkdir()
    (folder / "estimate.json").write_text(json.dumps(estimate))
    z = ((-w if observation == "wall-offset" else w) - 4 * n) / np.sqrt(17)
    q = matrix_quat(np.column_stack((u, np.cross(z, u), z)))
    ends = (("start", .2, -1, .0018, .0066), ("goal", 0., 1, .0012, .0034))
    points = []
    rescan = observation != "pre-weld"
    extension = .0016 if rescan else 0.
    wall_offsets = {"start": .00035, "goal": -.0002}
    for end, travel, inward, stagger, measured_height in ends:
        station = stagger + extension + ke.PLATE_WIRE_RADIUS_M
        stations = station + np.linspace(-.00055, .00055, 60)
        origins = square_top + travel * u + np.outer(stations, u * inward)
        if observation == "at-tip":
            points.extend(origins + .002 * w + (measured_height - .010) * n)
        if observation == "wall-offset":
            for height in np.linspace(-.00527, -.00473, 5):
                points.extend(origins + wall_offsets[end] * w + height * n)
        else:
            points.extend(origins + .0005 * w - .002 * n)   # returns near the upper lip
        stations = station + np.linspace(.0022, .0078, 60)
        origins = square_top + travel * u + np.outer(stations, u * inward)
        points.extend(origins + .002 * w - measured_height * n)   # opposite error farther in
    for end, travel, inward, stagger, measured_height in ends:
        nominal = root + (travel + .001) * u - .005 * w + .005 * n
        aim, info = ke.plate_square_wall_aim(tmp_path, end, nominal, q, bead_points=np.array(points) if rescan else None)
        local = (aim - square_top - travel * u) @ np.column_stack((u, w, n))
        height_trim = .001 * -inward if observation == "at-tip" else 0.
        depth = .005 - height_trim
        if observation == "wall-offset":
            clearance = max(0., wall_offsets[end])
            assert info["observed_wall_intrusion_mm"] == pytest.approx(1e3 * clearance)
        else:
            clearance = depth / 4
            assert "observed_wall_intrusion_mm" not in info
        np.testing.assert_allclose(local, [(stagger + extension + .0006) * inward, .0006 + clearance, -depth], atol=1e-10)
        assert info["depth_below_opening_mm"] == pytest.approx(depth * 1e3)
        assert info["inset_from_material_end_mm"] == pytest.approx(.6)
        assert info["design_length_extension_mm"] == pytest.approx(extension * 1e3)
        if observation == "at-tip":
            assert info["bead_trim"]["bead_surface_height_mm"] == pytest.approx(measured_height * 1e3)
            assert info["bead_trim"]["normal_shift_mm"] == pytest.approx(height_trim * 1e3)
        elif rescan:
            assert info["bead_trim"]["method"] == "nominal"
            assert info["bead_trim"]["normal_shift_mm"] == 0.
        else:
            assert "bead_trim" not in info


@pytest.mark.parametrize("cap_pass", [None, 4])
def test_post_weld_horizontal_fit_recovers_a_tilted_plate_above_the_table(tmp_path, cap_pass):
    from test_groove_estimate_model import SPEC, _scan
    from test_surface_band_estimate import cloud

    points, index, _origins, truth, optical = _scan(fill_depth=.8)
    if cap_pass is not None:
        points, index, _origins, truth = cloud()
    horizontal = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
    points = points @ horizontal.T
    optical[:, :3, :] = horizontal @ optical[:, :3, :]
    theta = np.radians(4.)
    c, s = np.cos(theta), np.sin(theta)
    tilt = np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])
    centre = points.mean(axis=0)
    points = centre + (points - centre) @ tilt.T
    # The fixture is horizontal, visible before/after the tilted specimen and below both ends.
    outside = np.r_[np.arange(23), np.arange(len(optical) - 23, len(optical))]
    x = np.linspace(points[:, 0].min(), points[:, 0].max(), 450)
    fixture = np.column_stack((np.tile(x, len(outside)), np.repeat(optical[outside, 1, 3], len(x)),
                               np.full(len(outside) * len(x), centre[2] - .024)))
    points = np.vstack((points, fixture))
    index = np.r_[index, np.repeat(outside, len(x))]
    prior = tmp_path / "prior"
    out = prior / "hongik_estimate"
    out.mkdir(parents=True)
    (out / "estimate.json").write_text(json.dumps({"u": (horizontal @ truth["u"]).tolist(),
                                                   "n_plate": [0., 0., 1.], "bevel_sign_w": 1}))
    logs = []
    result = ke.estimate_post_weld(points, index, optical, SPEC, np.array([0., 0., 1.]), prior,
                                   cap_pass=cap_pass, log=logs.append)
    assert result["plate_plane_initialization"] == "measured_normal_retry"
    assert result["length_mm"] == pytest.approx(200., abs=1.)
    if cap_pass is None:
        assert result["post_weld_feature"] == "opening_edges"
        assert min(result["edge_coverage"]) >= .95
    else:
        assert result["post_weld_feature"] == "bead_edges"
        assert result["allowed_passes"] == [4]
        assert result["surface_band"]["coverage"] >= .95
    np.testing.assert_allclose(result["n"], tilt[:, 2], atol=.003)


def test_coverage_check_flags_a_scan_that_starts_on_the_plate(tmp_path):
    P, fi, o = synthetic_scan(start=5.0)
    T = np.repeat(np.eye(4)[None], len(o), axis=0)
    T[:, :3, 3] = o
    np.savez(tmp_path / "scan.npz", points_world_m=P, points_frame_index=fi, T_world_optical=T)
    ok, message = check_scan_coverage(tmp_path)
    assert not ok and "starts on the plate" in message


def test_coverage_check_reports_frames_without_laser_points(tmp_path):
    transforms = np.repeat(np.eye(4)[None], 10, axis=0)
    np.savez(tmp_path / "scan.npz", points_world_m=np.empty((0, 3)),
             points_frame_index=np.empty(0, dtype=int), T_world_optical=transforms)
    ok, message = check_scan_coverage(tmp_path)
    assert not ok and "유효 레이저 점 0개 (10프레임)" in message


def test_coverage_check_reports_when_groove_depth_exceeds_sensor_range(tmp_path):
    sensor = pytest.importorskip("vc3dz_driver.valid")
    transforms = np.repeat(np.diag([1., -1., -1., 1.])[None], 20, axis=0)
    transforms[:, 0, 3] = np.linspace(0., .2, len(transforms))
    frame_index = np.repeat(np.arange(len(transforms)), 30)
    points = np.column_stack([transforms[frame_index, 0, 3], np.tile(np.linspace(-.05, .05, 30), len(transforms)),
                              np.full(len(frame_index), .5)])
    raw_z = np.full((len(transforms), 30), sensor.Z_VALID_MM[1] - 6.)
    np.savez(tmp_path / "scan.npz", points_world_m=points, points_frame_index=frame_index,
             T_world_optical=transforms, z_mm=raw_z)
    ok, message = check_scan_coverage(tmp_path)
    assert not ok and f"유효 상한 {sensor.Z_VALID_MM[1]:.0f} mm" in message


def test_unknown_estimator_is_refused():
    with pytest.raises(ValueError):
        run_estimate("other", "/x")


def test_specimen_spec_reads_the_hongik_job(tmp_path):
    job = tmp_path / "job.yaml"
    job.write_text(yaml.safe_dump({"specimen": {"thickness_mm": 12.0, "bevel_angle_deg": 35.0, "root_gap_mm": 4.0,
                                                "weld_length_mm": 300.0, "bevel_side": "left"},
                                   "qc_targets": {"root_gap_mm": {"tol": 0.4}, "weld_length_mm": {"tol": 1.0, "ambiguous": 6.0}}}))
    spec, tol, path = ke.specimen_spec(job)
    assert spec["thickness_mm"] == 12.0 and spec["weld_length_mm"] == 300.0 and spec["length_ambiguous_mm"] == 6.0
    assert tol["root_gap_mm"] == 0.4 and path == str(job)
    spec, _tol, path = ke.specimen_spec(tmp_path / "missing.yaml")
    assert spec["weld_length_mm"] == 200.0 and path is None


def test_a_seam_shorter_than_the_specimen_is_refused(tmp_path, monkeypatch):
    P, fi, o = synthetic_scan(skew_deg=0.0, plate_len=160.0)
    T = np.repeat(np.eye(4)[None], len(o), axis=0)
    T[:, :3, 3] = o
    d = tmp_path / "short_scan"
    d.mkdir()
    np.savez(d / "scan.npz", points_world_m=P, points_frame_index=fi, T_world_optical=T)
    calib = tmp_path / "calib.yaml"
    calib.write_text("parent_frame: laser_link\nxyz: [0, 0, 0]\nrpy: [0, 0, 0]\n")
    monkeypatch.setattr(ke, "default_job_path", lambda: None)
    with pytest.raises(ke.GrooveEstimateError, match="specimen is 200 mm"):
        ke.run_kiro_estimate(d, calib_path=calib, template=TEMPLATE, log=lambda t: None)


def test_an_estimate_with_a_misread_end_gives_no_correction_or_targets(tmp_path, monkeypatch):
    # Hongik read the S end 37 mm short on 20261015-104624: its correction put the goal 35 mm past the plate
    out = tmp_path / "s_scan" / "hongik_estimate"
    out.mkdir(parents=True)
    ends = {"S": {"point_m": [0.0, -1.574, 0.564]}, "E": {"point_m": [0.0, -1.7365, 0.562]}}
    (out / "estimate.json").write_text(json.dumps({"u": [0, -1, 0], "n_plate": [0, 0, 1], "ends": ends}))
    monkeypatch.setattr(ke, "default_job_path", lambda: None)
    with pytest.raises(ValueError, match="162"):
        sc.compute_correction(tmp_path / "s_scan", references=[])
    from construct_robot.application import scan_four_pass
    with pytest.raises(ValueError, match="misread"):
        scan_four_pass.write_four_pass_teaching(tmp_path / "s_scan", None, orientations={}, out_dir=tmp_path / "o")
    ends["S"]["point_m"] = [0.0, -1.5365, 0.564]
    (out / "estimate.json").write_text(json.dumps({"u": [0, -1, 0], "n_plate": [0, 0, 1], "ends": ends}))
    assert ke.check_estimate_length(tmp_path / "s_scan") == pytest.approx(200.0, abs=0.1)


def test_centred_scan_poses_put_the_laser_straight_down_over_the_groove_centre(scan):
    d, calib = scan
    meta = json.loads((d / "scan.json").read_text())
    meta["scan_start_tcp"] = {"position_m": [0.05, -1.485, 0.9], "orientation_xyzw": [0.0, 0.0, 0.0, 1.0]}
    (d / "scan.json").write_text(json.dumps(meta))
    ke.run_kiro_estimate(d, calib_path=calib, template=TEMPLATE, log=lambda t: None)
    poses = ke.centred_scan_poses(d)
    from construct_robot.core.scan_reference import quat_matrix
    for name, along in (("C", -0.030), ("D", 0.200 + 0.030)):
        position, quat = poses[name]
        # bevel on -lateral (corner 1 at x -2.5 mm): the groove centre is half the root gap toward the 90 deg face
        assert position[0] == pytest.approx(0.0, abs=0.0006)
        assert position[1] == pytest.approx(-1.5 - along, abs=0.002)
        assert position[2] == pytest.approx(0.9, abs=0.001)
        np.testing.assert_allclose(quat_matrix(quat)[:, 2], [0.0, 0.0, -1.0], atol=1e-4)   # fitted plate normal


@pytest.mark.parametrize("value", ["", "inf", "NaN", "abc", 0, -1])
def test_invalid_plate_length_is_refused(value):
    with pytest.raises(ValueError, match="설계 길이"):
        ke.plate_length_mm(value)


def test_missing_bare_plate_landmark_refuses_the_correction(scan, monkeypatch):
    folder, calib = scan
    (folder / "scan.json").write_text(json.dumps({"task": "1G", "purpose": "plate_correction"}))

    def reject_edge(*args):
        raise ke.GrooveEstimateError("opening edges are not straight")

    monkeypatch.setattr(ke, "_opening_edge_model", reject_edge)
    with pytest.raises(ke.GrooveEstimateError, match="상면·윗모서리 정합 실패 .* opening edges are not straight"):
        ke.run_kiro_estimate(folder, calib_path=calib, template=TEMPLATE, bevel_direction="-X", log=lambda _: None)
    assert not (folder / ke.ESTIMATE_DIR / "estimate.json").exists()


def test_initial_plate_scan_uses_the_shoulders_and_defers_the_length_check(scan, monkeypatch):
    folder, calib = scan
    points, index, origins = synthetic_scan(plate_len=371.3, end=397., skew_deg=0.)
    optical = np.repeat(np.eye(4)[None], len(origins), axis=0)
    optical[:, :3, 3] = origins
    np.savez(folder / "scan.npz", points_world_m=points, points_frame_index=index, T_world_optical=optical)
    monkeypatch.setattr(ke, "estimate_groove", lambda *_a, **_kw: pytest.fail("used the legacy interior fit"))
    meta = folder / "scan.json"

    def estimate(stage):
        meta.write_text(json.dumps({"task": "1G", "purpose": stage, "weld_length_mm": 380.}))
        return ke.run_kiro_estimate(folder, calib_path=calib, template=TEMPLATE, check_coverage=True,
                                    bevel_direction="-X", log=lambda _: None)["groove"]

    initial = estimate("plate_initial")
    assert initial["length_scanned_mm"] == pytest.approx(371.3, abs=2.)
    assert initial["length_mm"] == pytest.approx(380.)
    assert initial["section_source"] == "specimen_design"
    with pytest.raises(ke.GrooveEstimateError, match="상면에서 관측한 길이 .* 설계 380 mm"):
        estimate("plate_correction")


def test_380_mm_plate_uses_the_recorded_design_length_and_checks_both_ends(scan):
    folder, calib = scan
    points, index, origins = synthetic_scan(plate_len=380., end=395., skew_deg=0.)
    optical = np.repeat(np.eye(4)[None], len(origins), axis=0)
    optical[:, :3, 3] = origins
    np.savez(folder / "scan.npz", points_world_m=points, points_frame_index=index, T_world_optical=optical)
    for design in (380., 200.):
        (folder / "scan.json").write_text(json.dumps({"task": "1G", "purpose": "plate_reference_correction",
                                                     "weld_length_mm": design}))
        def estimate():
            return ke.run_kiro_estimate(folder, calib_path=calib, template=TEMPLATE, check_coverage=True,
                                        bevel_direction="-X", log=lambda _: None)
        if design == 200.:
            with pytest.raises(ke.GrooveEstimateError, match="설계 200 mm"):
                estimate()
        else:
            result = estimate()
            assert result["groove"]["length_registration"] == "weld_start"
            assert result["groove"]["length_scanned_mm"] == pytest.approx(380., abs=2.)
            assert ke.check_estimate_length(folder) == pytest.approx(380.)
            observed = result["groove"]["opening_landmarks_world_m"]
            landmarks = ke.measured_opening_landmarks(folder, "-X")
            section = ke.measured_plate_top_section(folder, "-X")
            np.testing.assert_allclose(section["normal_world"], result["groove"]["plate_top_normal_world"])
            np.testing.assert_allclose(np.diff(section["square_top_m"], axis=0) @ section["normal_world"], 0., atol=1e-12)
            for feature in ("square_top", "bevel_top"):
                np.testing.assert_allclose(landmarks[feature]["start"], observed[feature]["E"])
                np.testing.assert_allclose(landmarks[feature]["goal"], observed[feature]["S"])


def test_post_weld_scan_short_only_at_the_goal_end_is_used():
    """Operator 2026-11-29: after P1 the goal end of one plate top stayed unread (367.9 mm, ends 15.5 / 0.26 mm)."""
    from construct_robot.application.kiro_estimate import post_weld_goal_end_short
    groove = {"end_side_difference_mm": [-15.55, 0.26]}           # S = goal (E->S), E = start
    assert post_weld_goal_end_short(groove, -12.1, "E->S")
    assert not post_weld_goal_end_short(groove, -12.1, "S->E")    # then the START end is the unread one
    assert not post_weld_goal_end_short(groove, -25.0, "E->S")    # more than an end region
    assert not post_weld_goal_end_short(groove, +6.0, "E->S")     # longer: not an unread end
    assert not post_weld_goal_end_short({"end_side_difference_mm": [-15.5, 3.0]}, -12.1, "E->S")
    assert not post_weld_goal_end_short({}, -12.1, "E->S")
    # after P2: the square plate lost 33 mm at the goal, the bevel plate still read 376 mm (mean 359.5 mm)
    assert post_weld_goal_end_short({"end_side_difference_mm": [-33.0, 0.2]}, -20.5, "E->S")
    assert not post_weld_goal_end_short({"end_side_difference_mm": [-10.0, 0.2]}, -20.5, "E->S")  # both plates short


def test_1g_design_length_end_measured_at_the_wire_station_not_the_short_overlap():
    """Operator 2026-11-29: spatter near the goal shortened the observed overlap by 20 mm; the P2 goal toe must be
    measured where the wire goes (design end - wire radius), not 0.6 mm inside the shortened overlap."""
    import numpy as np
    from construct_robot.application import kiro_estimate as ke
    from construct_robot.application.scan_four_pass import design_end_station_aim
    est = {"u": [1., 0., 0.], "n_plate": [0., 0., 1.], "weld_direction": "S->E", "bevel_sign_w": 1,
           "groove": {"root_gap_mm": 5.0, "material_length_mm": 360.0},
           "ends": {"S": {"point_m": [0., .005, 0.]}, "E": {"point_m": [.38, .005, 0.]}}}
    aim = np.array([.359, .002, .004])                                  # placed at the short overlap end
    goal = design_end_station_aim(est, "goal", aim)
    assert goal[0] == pytest.approx(.38 - ke.PLATE_WIRE_RADIUS_M) and goal[1:] == pytest.approx(aim[1:])
    assert ke.plate_feature_inset(est, "goal", 2, goal, from_design_end=True) == pytest.approx(ke.PLATE_WIRE_RADIUS_M)
    assert ke.plate_feature_inset(est, "goal", 2, goal) == pytest.approx(ke.PLATE_WIRE_RADIUS_M)  # clamped (old rule)
    assert design_end_station_aim(est, "start", np.array([.003, .002, .004]))[0] == pytest.approx(ke.PLATE_WIRE_RADIUS_M)


def test_design_end_pools_consistent_sections_when_the_wire_station_is_unresolved(monkeypatch):
    """Operator 2026-11-29: spatter near the goal -> no toe at the wire station, an outlier next to the spatter."""
    import numpy as np
    from construct_robot.application import kiro_estimate as ke
    est = {"u": [1., 0., 0.], "n_plate": [0., 0., 1.], "weld_direction": "S->E", "bevel_sign_w": 1,
           "groove": {"root_gap_mm": 5.0, "material_length_mm": 360.0, "post_weld_reference_scan": "/x"},
           "ends": {"S": {"point_m": [0., .005, 0.]}, "E": {"point_m": [.38, .005, 0.]}}}

    def measured(e, points, end, number, inset, from_design_end=False):
        if inset < .0125:
            return None
        height = .0066 if abs(inset - .0136) < 1e-9 else .0033             # one spatter outlier
        return np.array([.38 - inset, 0., height]), {"toe_across_mm": 1.0, "toe_height_mm": height * 1e3,
                                                     "wall_lip_mm": 0.}
    monkeypatch.setattr(ke, "_plate_end_measurement", measured)
    aim = np.array([.38 - ke.PLATE_WIRE_RADIUS_M, 0., .003])
    info = ke.plate_rescan_end_feature(est, np.zeros((1, 3)), (est, np.zeros((1, 3))), "goal", 2, aim,
                                       from_design_end=True)
    assert "target_review_required" not in info
    assert info["toe_height_mm"] == pytest.approx(3.3) and 13.6 not in info["measured_sections_from_design_end_mm"]
    assert info["feature_world_m"][0] == pytest.approx(.38 - ke.PLATE_WIRE_RADIUS_M)     # the wire station kept
