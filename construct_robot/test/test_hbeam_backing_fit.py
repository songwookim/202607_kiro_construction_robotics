"""H-beam position calibration: I / O / J on the backing bar, K / L on the beam end (operator 2026-11-22)."""

import math
import os

import numpy as np
import pytest
import yaml

from construct_robot.application import hbeam_backing_fit as fit_mod

DOWN = (-0.5194, 0.8059, -0.2818, 0.0366)          # the 22:3x touch attitude


def _pose(x, y, z, roll=0.0, pitch=0.0, yaw=0.0):
    def rot(axis, deg):
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
                "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rot("z", yaw) @ rot("y", pitch) @ rot("x", roll), (x, y, z)
    return T


WORLD_FROM_BASE = _pose(0.0, -0.5, 0.33)
TRUTH = _pose(0.3632, -1.0797, -0.1812, 1.19, 0.56, 177.49)


def _write_states(folder, T_base_model, stickout_mm=19.5, noise=None, source="measured_joint_fk", beam_end_mm=16.0):
    """The six states as the operator's touches; the real beam end beam_end_mm farther along the beam (model +x)."""
    from construct_robot.core.scan_reference import quat_matrix
    q = np.asarray(DOWN) / np.linalg.norm(DOWN)
    for i, (key, (state, model)) in enumerate(fit_mod.CORNERS.items()):
        m = np.asarray(model, float) + ([beam_end_mm, 0.0, 0.0] if key in fit_mod.FAR_CORNERS else 0.0)
        tip_base = T_base_model @ np.r_[m * 1e-3, 1.0]
        if noise is not None:
            tip_base[:3] += noise[i]
        tip_world = (WORLD_FROM_BASE @ tip_base)[:3]
        tcp = tip_world - quat_matrix(q) @ np.array([0.0, 0.0, stickout_mm * 1e-3])
        (folder / f"right_manipulator_{state}_state.yaml").write_text(yaml.safe_dump({
            "tcp_pose_world": {"position_m": dict(zip("xyz", map(float, tcp))),
                               "orientation_xyzw": dict(zip("xyzw", map(float, q)))},
            "capture_provenance": {"capture_source": source, "joint_state_timestamp": 1795354152.0 + i}}))


def _fit(folder):
    return fit_mod.fit_rigid(fit_mod.taught_touches(folder, 19.5, WORLD_FROM_BASE))


def test_a_tilted_placement_is_recovered_and_the_longer_beam_end_does_not_bias_it(tmp_path):
    _write_states(tmp_path, TRUTH)
    fit = _fit(tmp_path)
    np.testing.assert_allclose(fit["matrix"], TRUTH, atol=1e-8)
    np.testing.assert_allclose(fit["rpy_deg"], [1.19, 0.56, 177.49], atol=1e-6)
    assert fit["reasons"] == [] and max(fit["residual_mm"].values()) < 1e-4
    assert fit["far_along_mm"]["K"] == pytest.approx(16.0, abs=1e-4)      # reported, not fitted away
    assert fit["sizes_mm"]["I-O"] == pytest.approx(20.0) and fit["sizes_mm"]["K-L"] == pytest.approx(200.0)


def test_one_mm_touch_noise_keeps_the_tilt_within_0_6_degree(tmp_path):
    rng = np.random.default_rng(3)
    worst = 0.0
    for _ in range(20):
        _write_states(tmp_path, TRUTH, noise=rng.normal(0, 0.001, (5, 3)))
        R = _fit(tmp_path)["matrix"][:3, :3].T @ TRUTH[:3, :3]
        worst = max(worst, math.degrees(math.acos(min(1.0, (np.trace(R) - 1) / 2))))
    assert worst < 0.6


def test_wrong_corners_ik_rewritten_and_old_touches_are_refused(tmp_path):
    off = np.zeros((5, 3))
    off[2] = (0.0, 0.030, 0.0)                     # J 30 mm off: not the bar corner
    _write_states(tmp_path, TRUTH, noise=off)
    fit = _fit(tmp_path)
    assert fit["reasons"]
    with pytest.raises(ValueError, match="기준"):
        fit_mod.apply_fit(fit, {}, 19.5, path=tmp_path / "placement.yaml")
    _write_states(tmp_path, TRUTH, beam_end_mm=60.0)
    assert any("보 길이" in r for r in _fit(tmp_path)["reasons"])
    _write_states(tmp_path, TRUTH, source="moveit_ik")               # an Apply P# re-solved the states
    with pytest.raises(ValueError, match="찍은 값이 아님"):
        fit_mod.taught_touches(tmp_path, 19.5, WORLD_FROM_BASE)
    _write_states(tmp_path, TRUTH)
    path = tmp_path / "right_manipulator_weld_finish_state.yaml"
    doc = yaml.safe_load(path.read_text())
    doc["capture_provenance"]["joint_state_timestamp"] -= 7200      # L from two hours before
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(ValueError, match="L"):
        fit_mod.taught_touches(tmp_path, 19.5, WORLD_FROM_BASE)


def test_apply_writes_a_placement_the_launch_takes_and_keeps_the_previous(tmp_path):
    import xml.etree.ElementTree as ET
    from pathlib import Path
    from construct_robot.core.hbeam_placement import fixed_transform, move_hbeam_joint
    _write_states(tmp_path, TRUTH)
    touches = fit_mod.taught_touches(tmp_path, 19.5, WORLD_FROM_BASE)
    fit = fit_mod.fit_rigid(touches)
    target = tmp_path / "placement.yaml"
    target.write_text(yaml.safe_dump({"schema": "hongik.lab_hbeam_placement/1", "placeholder": True,
                                      "teach_accuracy": {"robot_point_mm": 2.0}}))
    path, backup = fit_mod.apply_fit(fit, touches, 19.5, path=target)
    doc = yaml.safe_load(path.read_text())
    assert backup.is_file() and yaml.safe_load(backup.read_text())["placeholder"] is True
    assert doc["placeholder"] is False and doc["landmark_fit"]["mode"] == "real"         # moveit.launch applies it
    assert doc["teach_accuracy"] == {"robot_point_mm": 2.0}                              # the rest is kept
    urdf = Path(__file__).resolve().parents[2] / "construct_description/urdf_0528/construct_robot_0528_hongik_v5.urdf"
    robot = ET.parse(urdf).getroot()
    move_hbeam_joint(robot, doc)
    base = fixed_transform(robot, "World", "robot_base_link")
    np.testing.assert_allclose(np.linalg.inv(base) @ fixed_transform(robot, "World", "hongik_hbeam_link"), TRUTH,
                               atol=1e-8)
