"""Offline 380 mm readiness checks; synthetic geometry is not hardware qualification.

Reuse the 200 mm specimen generator, extending only its longitudinal dimension.
No ROS nodes, live calibration writes, robot motion, or GUI interaction.
"""

import json

import numpy as np
import pytest

from construct_robot.application import kiro_estimate as ke
from construct_robot.core.groove_estimate import (
    GrooveEstimateError, estimate_groove_model, estimate_groove_outline,
    fit_ends_to_length,
)
from test_groove_estimate_model import SPEC, _scan


def _check_corners(g, truth):
    assert ke.specimen_length_for(g["length_mm"], SPEC) == 380.0
    assert abs(g["length_mm"] - 380.0) < 3.0
    fitted = fit_ends_to_length(g, 380.0)
    basis = np.c_[truth["u"], truth["w"], (0.0, 1.0, 0.0)]
    for end in ("S", "E"):
        error = (fitted["corner1_" + end] - truth[end]) @ basis * 1000.0
        assert np.all(np.abs(error) < [0.6, 0.25, 0.1]), (end, error)


@pytest.mark.parametrize("angle,shift", [(0., (0., 0.)), (8., (30., -12.)), (-8., (-25., 15.))])
@pytest.mark.parametrize("fill", [None, 5.0])
def test_380_open_and_root_filled_groove_with_scan_centred_on_its_span(angle, shift, fill):
    centre = 15.0 + shift[0] + 190.0 * np.sin(np.radians(angle))
    P, fi, O, truth, T = _scan(angle, shift, fill, centre_x=centre, length_mm=380.0)
    # Point noise only: deliberately not a simulation of pose-dependent calibration error.
    P = P + np.random.default_rng(10).normal(0.0, 0.03e-3, P.shape)
    g = estimate_groove_model(P, fi, O, spec=SPEC, up=(0, 1, 0), optical_frames=T)
    assert abs(g["root_gap_mm"] - 5.0) < 0.25
    _check_corners(g, truth)


def test_380_does_not_silently_accept_200_scan_pose_when_groove_leaves_laser_fan():
    P, fi, O, _, T = _scan(-8.0, (-25.0, 15.0), length_mm=380.0)
    with pytest.raises(GrooveEstimateError, match="laser line does not reach"):
        estimate_groove_model(P, fi, O, spec=SPEC, up=(0, 1, 0), optical_frames=T)


def test_1g_interior_estimator_also_recognises_380_without_changing_the_job():
    from construct_robot.core.groove_estimate import estimate_groove
    from test_groove_estimate import synthetic_scan
    P, fi, O = synthetic_scan(end=395.0, plate_len=380.0, skew_deg=0.0)
    g = estimate_groove(P, fi, O, spec=SPEC)
    assert ke.specimen_length_for(g["length_mm"], SPEC) == 380.0
    assert abs(g["length_mm"] - 380.0) < 3.0
    assert abs(g["root_gap_mm"] - 5.0) < 0.3
    assert abs(g["depth_mm"] - 10.0) < 0.3


@pytest.mark.parametrize("which", ["start", "end"])
def test_380_requires_scan_past_both_physical_ends(which):
    P, fi, O, _, T = _scan(length_mm=380.0)
    # Keep 5..410 mm or -30..200 mm of a physical 380 mm plate.
    keep_frames = np.arange(len(O))[35:] if which == "start" else np.arange(len(O))[:231]
    mask = np.isin(fi, keep_frames)
    remap = np.full(len(O), -1, dtype=int)
    remap[keep_frames] = np.arange(len(keep_frames))
    with pytest.raises(GrooveEstimateError, match="scan (starts|ends) on the plate"):
        estimate_groove_model(P[mask], remap[fi[mask]], O[keep_frames], spec=SPEC,
                              up=(0, 1, 0), optical_frames=T[keep_frames])


@pytest.mark.parametrize("angle", [0.0, 3.0, -3.0])
def test_380_covered_groove_uses_its_own_bare_outer_edge_reference(angle):
    P, fi, O, _, T = _scan(centre_x=67.0, standoff_m=0.5, length_mm=380.0)
    bare = estimate_groove_model(P, fi, O, spec=SPEC, up=(0, 1, 0), optical_frames=T)
    reference = dict(bare["bevel_plate_edge"], bevel_world=bare["bevel_world"],
                     root_gap_mm=bare["root_gap_mm"], source="synthetic_380_bare")
    centre = 67.0 - 10.0 + 190.0 * np.sin(np.radians(angle))
    P, fi, O, truth, T = _scan(angle, (-10., 8.), fill_depth=0.2, centre_x=centre,
                              standoff_m=0.5, length_mm=380.0)
    g = estimate_groove_outline(P, fi, O, reference=reference, optical_frames=T,
                               spec=SPEC, up=(0, 1, 0))
    _check_corners(g, truth)


def test_380_estimate_and_gui_root_targets_keep_full_span(tmp_path, monkeypatch):
    from construct_robot.application import scan_correction as sc, scan_four_pass as fp
    from construct_robot.application import tcp_calibration as tc, pass_postures as pp
    from test_kiro_estimate import TEMPLATE

    # Isolate every calibration / teaching / archive destination from the live cell.
    for module in (sc, fp):
        monkeypatch.setattr(module, "scan_teaching_dir", lambda: tmp_path / "teaching")
    monkeypatch.setattr(ke, "_teaching_dir", lambda: tmp_path / "teaching")
    monkeypatch.setattr(ke, "default_job_path", lambda: None)
    monkeypatch.setattr(tc, "load_offset", lambda path=None: None)
    monkeypatch.setattr(sc, "TCP_TO_WIRE_TIP_M", None)
    monkeypatch.setattr(pp, "posture_directory", lambda position: tmp_path / "postures")
    monkeypatch.setattr(fp, "history_dir", lambda scan_dir: tmp_path / "history")
    monkeypatch.setattr(fp, "root_aim_mode_3g", lambda: "wall_nominal")
    monkeypatch.setenv("KIRO_SCAN_ROOT", str(tmp_path / "no_1g_scans"))
    monkeypatch.setenv("KIRO_SCAN_ROOT_3G", str(tmp_path))
    P, fi, O, truth, T = _scan(length_mm=380.0)
    scan = tmp_path / "380_scan"
    scan.mkdir()
    np.savez(scan / "scan.npz", points_world_m=P, points_frame_index=fi, T_world_optical=T)
    (scan / "scan.json").write_text(json.dumps({"status": "OK", "task": "3G"}))
    calib = tmp_path / "calib.yaml"
    calib.write_text("parent_frame: laser_link\nxyz: [0, 0, 0]\nrpy: [0, 0, 0]\n")
    report = ke.run_kiro_estimate(scan, weld_direction="S->E", calib_path=calib,
                                 template=TEMPLATE, log=lambda text: None)
    assert report["status"] == "OK"
    assert ke.check_estimate_length(scan) == pytest.approx(380.0, abs=1e-6)
    names = [f"right_manipulator_joint{i}" for i in range(1, 7)]
    q = [float(np.sqrt(0.5)), 0.0, 0.0, float(np.sqrt(0.5))]
    fp.save_pass_orientation((1, 2, 3, 4), q, (names, [0.0] * 6), (0, -1.7, 1),
                             "synthetic", weld_position="3G", seam_frame=fp.seam_frame_doc(scan))
    folder, targets = fp.write_four_pass_teaching(
        scan, None, orientations=fp.load_pass_orientations(weld_position="3G"),
        relative="hongik_aim", out_dir=tmp_path / "passes", position="3G")
    for k in (1, 2, 3):
        row = targets[k]
        delta = np.asarray(row["aim_goal"]) - row["aim_start"]
        assert 0.33 < float(delta @ truth["u"]) <= 0.381, (k, delta)
        assert (folder / f"pass_{k}.yaml").exists()
    assert np.linalg.norm(np.subtract(targets[1]["aim_goal"], targets[1]["aim_start"])) == pytest.approx(.380)
