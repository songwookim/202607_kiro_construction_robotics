"""Check H-beam landmark correspondence and the calibrated fixed-joint pose."""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import PyKDL as kdl
import pytest

from construct_robot.core.hbeam_placement import (
    BASE_FRAME, LANDMARKS, MODEL_FRAME, PLACEMENT_SCHEMA, fit_landmarks,
    fixed_transform, joint_line_displacement, joint_line_warning, move_hbeam_joint,
)


def test_landmark_fit_moves_only_the_beam_to_the_measured_pose():
    points = np.array(list(LANDMARKS.values()))
    kdl_rotation = kdl.Rotation.RPY(0.03, -0.04, 3.11)
    rotation = np.array([[kdl_rotation[row, col] for col in range(3)] for row in range(3)])
    translation = np.array([0.51, -1.07, -0.32])
    measured = points @ rotation.T * 1e-3 + translation
    transform, uncertainty, errors = fit_landmarks(points, measured, 2.0, 3.0)
    np.testing.assert_allclose(transform[:3, :3], rotation, atol=1e-12)
    np.testing.assert_allclose(transform[:3, 3], translation, atol=1e-12)
    assert max(errors.values()) < 1e-9
    assert uncertainty["translation_mm"] == [2.0] * 3
    assert all(sigma > 0 for sigma in uncertainty["rotation_deg"])

    urdf = Path(__file__).parents[2] / "construct_description/urdf_0528/construct_robot_0528_hongik_v5.urdf"
    robot = ET.parse(urdf).getroot()
    before = {joint.get("name"): ET.tostring(joint) for joint in robot.findall("joint")}
    move_hbeam_joint(robot, {"schema": PLACEMENT_SCHEMA, "frame": BASE_FRAME,
                            "model_in_base": {"matrix": transform.tolist()}})
    actual = np.linalg.solve(fixed_transform(robot, "World", BASE_FRAME), fixed_transform(robot, "World", MODEL_FRAME))
    np.testing.assert_allclose(actual, transform, atol=1e-10)
    assert [j.get("name") for j in robot.findall("joint") if ET.tostring(j) != before[j.get("name")]] == ["hongik_hbeam_joint"]
    assert robot.find(f"link[@name='{MODEL_FRAME}']/collision") is not None


def test_landmark_fit_rejects_an_outlier_and_a_collinear_point_set():
    points = np.array(list(LANDMARKS.values()))
    measured = points * 1e-3
    measured[1, 2] += 0.040
    with pytest.raises(ValueError, match="residuals exceed"):
        fit_landmarks(points, measured, 2.0, 3.0)
    line = np.array([[i * 100, 0, 0] for i in range(4)])
    with pytest.raises(ValueError, match="collinear"):
        fit_landmarks(line, line * 1e-3, 2.0, 3.0)


def test_joint_datum_uses_root_endpoints_even_when_rotation_moves_the_model_origin():
    decl = {"T": np.eye(4), "sigma_xi": np.full(3, .003)}
    root = np.array([[.2, .3, 1.], [.2, .5, 1.]])
    joint = {"root": root, "a": [-1, 0, 0], "n": [0, 0, 1]}
    pivot = root.mean(axis=0)

    pitch = .04
    c, s = np.cos(pitch), np.sin(pitch)
    fitted = np.eye(4)
    fitted[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    fitted[:3, 3] = pivot - fitted[:3, :3] @ pivot + [.002, .025, -.006]
    assert np.linalg.norm(fitted[:3, 3][[0, 2]]) > .016
    check = joint_line_displacement(decl, fitted, joint)
    assert check["worst_mm"] == pytest.approx(np.hypot(2, 6))
    assert check["limit_mm"] == pytest.approx(9 * np.sqrt(3))
    assert not joint_line_warning(check)

    fitted[:3, 3] += [.020, 0, 0]
    assert joint_line_warning(joint_line_displacement(decl, fitted, joint))


def test_joint_datum_checks_both_ends_when_the_centre_is_stationary():
    decl = {"T": np.eye(4), "sigma_xi": np.full(3, .003)}
    root = np.array([[0., -.1, 1.], [0., .1, 1.]])
    fitted = np.eye(4)
    fitted[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    check = joint_line_displacement(decl, fitted, {"root": root, "a": [-1, 0, 0], "n": [0, 0, 1]})
    assert check["worst_mm"] == pytest.approx(100)
    assert joint_line_warning(check)
