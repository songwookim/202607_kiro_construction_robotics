"""Tool-frame offsets in the Hongik robot model, without robot motion."""

import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest


def _zero_joint_pose(joints, link):
    if link not in joints:
        return np.eye(4)
    joint = joints[link]
    origin = joint.find("origin")
    xyz = [float(v) for v in origin.get("xyz", "0 0 0").split()] if origin is not None else [0., 0., 0.]
    rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()] if origin is not None else [0., 0., 0.]
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    transform = np.eye(4)
    transform[:3, :3] = [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]
    transform[:3, 3] = xyz
    return _zero_joint_pose(joints, joint.find("parent").get("link")) @ transform


@pytest.mark.parametrize("version,wire_length_m", [("v4", 0.020), ("v5", 0.018)])
def test_hongik_weld_reference_matches_nominal_wire_on_tcp_local_z(version, wire_length_m):
    path = Path(__file__).parents[2] / f"construct_description/urdf_0528/construct_robot_0528_hongik_{version}.urdf"
    robot = ET.parse(path).getroot()
    joints = {joint.find("child").get("link"): joint for joint in robot.findall("joint")}
    tcp = _zero_joint_pose(joints, "right_manipulator_ee_point")
    weld = _zero_joint_pose(joints, "hongik_weld_link")
    tcp_from_weld = np.linalg.solve(tcp, weld)
    expected = np.eye(4)
    expected[2, 3] = wire_length_m
    np.testing.assert_allclose(tcp_from_weld, expected, atol=1e-12)
    # The offset follows the rotated TCP axis, rather than the world's Z axis.
    np.testing.assert_allclose(weld[:3, 3] - tcp[:3, 3], tcp[:3, 2] * wire_length_m, atol=1e-12)
    assert joints["hongik_weld_link"].get("type") == "fixed"


@pytest.mark.parametrize("version", ["v4", "v5"])
def test_active_robot_tree_and_srdf_references_are_consistent(version):
    root = Path(__file__).parents[2]
    robot = ET.parse(root / f"construct_description/urdf_0528/construct_robot_0528_hongik_{version}.urdf").getroot()
    links = [link.get("name") for link in robot.findall("link")]
    assert len(links) == len(set(links))
    assert not any(name.startswith("weld_point") for name in links)
    children = {}
    joint_names = set()
    for joint in robot.findall("joint"):
        parent = joint.find("parent").get("link")
        child = joint.find("child").get("link")
        assert parent in links and child in links
        assert child not in children
        assert joint.get("name") not in joint_names
        children[child] = parent
        joint_names.add(joint.get("name"))
    assert set(links) - set(children) == {"World"}
    for link in links:
        seen = set()
        while link in children:
            assert link not in seen, "Cycle in the robot model"
            seen.add(link)
            link = children[link]
        assert link == "World"

    semantic = ET.parse(root / f"construct_moveit_config/config/construct_robot_0528_hongik_{version}.srdf").getroot()
    for element in semantic.iter():
        for attribute in ("link1", "link2", "parent_link", "base_link", "tip_link"):
            if attribute in element.attrib:
                assert element.get(attribute) in links
        if element.tag == "link":
            assert element.get("name") in links
        if element.tag == "joint":
            assert element.get("name") in joint_names
