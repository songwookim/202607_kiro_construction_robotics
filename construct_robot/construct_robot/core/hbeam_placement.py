"""Rigid H-beam registration and conversion to the v5 fixed joint origin."""

import math
import xml.etree.ElementTree as ET

import numpy as np


LANDMARKS = {
    "A": (9.9999, 300, 1516),
    "B": (9.9999, 500, 1516),
    "C": (1020, 300, 1016),
    "D": (820.0577, 500, 1016),
}
BASE_FRAME = "robot_base_link"
MODEL_FRAME = "hongik_hbeam_link"
PLACEMENT_SCHEMA = "hongik.lab_hbeam_placement/1"
JOINT_PLACEMENT_WARNING = "WARNING: the taught joint line lies "


def joint_line_displacement(declaration, fitted, joint):
    """Compare corresponding root ends in the declared joint's transverse plane."""
    original = declaration["T"]
    fitted = np.asarray(fitted, dtype=float)
    root = joint["root"]
    if fitted.shape != (4, 4) or not np.isfinite(fitted).all():
        raise ValueError("The fitted joint placement has an invalid transform")
    ends = root @ (fitted[:3, :3] - original[:3, :3]).T + (fitted[:3, 3] - original[:3, 3])
    transverse_axes = original[:3, :3] @ np.column_stack((joint["a"], joint["n"]))
    transverse_mm = 1000 * (ends @ transverse_axes)
    distances = np.linalg.norm(transverse_mm, axis=1)
    limit = 3000 * float(np.linalg.norm(declaration["sigma_xi"][:3]))
    worst = int(np.argmax(distances))
    return dict(ends_across_normal_mm=transverse_mm.tolist(), worst_end=("S", "E")[worst],
                worst_mm=float(distances[worst]), limit_mm=limit)


def joint_line_warning(check):
    if check["worst_mm"] > check["limit_mm"]:
        return (f"{JOINT_PLACEMENT_WARNING}{check['worst_mm']:.1f} mm across/normal from the declared joint "
                f"at {check['worst_end']} - beyond 3 x the declared translation sigma ({check['limit_mm']:.1f} mm)")
    return ""


def fit_landmarks(model_xyz_mm, measured_xyz_m, point_sigma_mm, max_residual_mm):
    """Fit base <- MODEL with positive handedness and report a placement prior."""
    if not all(math.isfinite(v) and v > 0 for v in (point_sigma_mm, max_residual_mm)):
        raise ValueError("Point uncertainty and residual limit must be positive")
    model = np.asarray(model_xyz_mm, dtype=float) * 1e-3
    measured = np.asarray(measured_xyz_m, dtype=float)
    if model.shape != measured.shape or model.shape != (len(LANDMARKS), 3):
        raise ValueError("Four matched landmarks are required")
    if not np.isfinite(model).all() or not np.isfinite(measured).all():
        raise ValueError("Landmark coordinates must be finite")
    center = model.mean(axis=0)
    target_center = measured.mean(axis=0)
    x, y = model - center, measured - target_center
    for points in (x, y):
        if np.linalg.svd(points, compute_uv=False)[1] <= 3 * point_sigma_mm * 1e-3:
            raise ValueError("Landmarks are almost collinear at the stated point uncertainty")
    u, _, vt = np.linalg.svd(x.T @ y)
    handedness = np.linalg.det(vt.T @ u.T)
    rotation = vt.T @ np.diag([1.0, 1.0, handedness]) @ u.T
    if rotation[2, 2] <= 0:
        raise ValueError("The fitted MODEL Z axis points below the robot base horizon. Check the landmark labels.")
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = target_center - rotation @ center
    errors_mm = 1e3 * np.linalg.norm(x @ rotation.T - y, axis=1)
    worst_mm = float(errors_mm.max())
    if worst_mm > max_residual_mm:
        residuals = ", ".join(f"{name}={value:.2f}" for name, value in zip(LANDMARKS, errors_mm))
        raise ValueError(f"Landmark residuals exceed {max_residual_mm:g} mm: {residuals} mm")
    sigma_mm = max(point_sigma_mm, worst_mm)
    inertia = (x * x).sum() * np.eye(3) - x.T @ x
    rotation_sigma_deg = math.degrees(sigma_mm * 1e-3 / math.sqrt(np.linalg.eigvalsh(inertia)[0]))
    return transform, {
        "translation_mm": [sigma_mm] * 3, "rotation_deg": [rotation_sigma_deg] * 3,
        "at": center.tolist(), "source": "Landmark geometry, declared contact-point uncertainty and fit residuals",
    }, dict(zip(LANDMARKS, errors_mm.tolist()))


def fixed_transform(robot, start, end):
    from construct_robot.core.keyboard_jog_kinematics import ArmChain

    by_child = {joint.find("child").get("link"): joint for joint in robot.findall("joint")}
    segment = ET.Element("robot", name="hbeam_fixed_chain")
    name = end
    while name != start:
        joint = by_child.get(name)
        if joint is None or joint.get("type") != "fixed":
            raise ValueError(f"Expected a fixed chain from {start} to {end}")
        ET.SubElement(segment, "link", name=name)
        segment.append(joint)
        name = joint.find("parent").get("link")
    ET.SubElement(segment, "link", name=start)
    chain = ArmChain(ET.tostring(segment), start, end)
    position, rotation = chain.fk([])
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = position
    return transform


def move_hbeam_joint(robot, placement):
    import PyKDL as kdl

    base_from_model = np.asarray(placement["model_in_base"]["matrix"], dtype=float)
    if placement.get("schema") != PLACEMENT_SCHEMA or placement.get("frame") != BASE_FRAME:
        raise ValueError(f"H-beam placement must be expressed in {BASE_FRAME}")
    if base_from_model.shape != (4, 4) or not np.isfinite(base_from_model).all():
        raise ValueError("Invalid H-beam placement matrix")
    rotation = base_from_model[:3, :3]
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
            or not math.isclose(np.linalg.det(rotation), 1.0, abs_tol=1e-6)
            or not np.allclose(base_from_model[3], [0, 0, 0, 1])):
        raise ValueError("H-beam placement must be a rigid transform")
    joint = robot.find("joint[@name='hongik_hbeam_joint']")
    parent = joint.find("parent").get("link")
    root_from_parent = fixed_transform(robot, "World", parent)
    root_from_base = fixed_transform(robot, "World", BASE_FRAME)
    parent_from_model = np.linalg.solve(root_from_parent, root_from_base @ base_from_model)
    rpy = kdl.Rotation(*parent_from_model[:3, :3].flatten()).GetRPY()
    origin = joint.find("origin")
    origin.set("xyz", " ".join(f"{v:.12g}" for v in parent_from_model[:3, 3]))
    origin.set("rpy", " ".join(f"{v:.12g}" for v in rpy))
