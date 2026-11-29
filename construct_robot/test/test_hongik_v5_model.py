"""Validate the delivered EOAT2 geometry and its integration without robot motion."""

import ast
import hashlib
import itertools
import json
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import numpy as np

from test_hongik_tool_frames import _zero_joint_pose


ROOT = Path(__file__).parents[2]
DESCRIPTION = ROOT / "construct_description"


def _robot(version="v5"):
    return ET.parse(
        DESCRIPTION / f"urdf_0528/construct_robot_0528_hongik_{version}.urdf"
    ).getroot()


def test_eoat2_tcp_sensor_and_wire_match_delivery_frames():
    robot = _robot()
    joints = {j.find("child").get("link"): j for j in robot.findall("joint")}
    base = _zero_joint_pose(joints, "hongik_eoat_base_link")
    tcp = np.linalg.solve(base, _zero_joint_pose(joints, "right_manipulator_ee_point"))
    np.testing.assert_allclose(
        tcp[:3, 3], [-0.237301943113, 0.00024995555, 0.426250814105], atol=1e-9,
    )
    np.testing.assert_allclose(tcp[:3, 2], [-0.5, 0, np.sqrt(3) / 2], atol=1e-6)
    optical = np.linalg.solve(base, _zero_joint_pose(joints, "hongik_profiler_optical_frame"))
    np.testing.assert_allclose(optical[:3, 3], [0.01, 0, 0.1281], atol=1e-6)
    np.testing.assert_allclose(
        _zero_joint_pose(joints, "hongik_wire_tip"),
        _zero_joint_pose(joints, "hongik_weld_link"), atol=1e-12,
    )
    wire = robot.find("link[@name='hongik_welding_wire_link']")
    for tag in ("visual", "collision"):
        cylinder = wire.find(f"{tag}/geometry/cylinder")
        assert float(cylinder.get("length")) == 0.018
        assert float(cylinder.get("radius")) == 0.0006
        centre = np.fromstring(wire.find(f"{tag}/origin").get("xyz"), sep=" ")
        # Both shapes start at the contact-tip face and end at the tip frame.
        np.testing.assert_allclose(centre - [0, 0, 0.009], [0, 0, 0], atol=1e-12)
        tip = np.linalg.solve(
            _zero_joint_pose(joints, "right_manipulator_ee_point"),
            _zero_joint_pose(joints, "hongik_wire_tip"),
        )
        np.testing.assert_allclose(centre + [0, 0, 0.009], tip[:3, 3], atol=1e-12)


def test_arm_kinematics_are_preserved_from_local_v4():
    old = {j.get("name"): j for j in _robot("v4").findall("joint")}
    new = {j.get("name"): j for j in _robot().findall("joint")}
    # Exact joint definitions preserve FK at every posture, including limits and axes.
    for name, joint in old.items():
        if name not in {"right_ee_point_joint", "hongik_laser_joint", "hongik_weld_joint"}:
            assert ET.tostring(joint).strip() == ET.tostring(new[name]).strip(), name


def test_eoat2_part_inertias_sum_to_the_cad_payload_without_counting_the_base_twice():
    robot = _robot()
    assert robot.find("link[@name='hongik_eoat_base_link']/inertial") is None
    joints = {j.find("child").get("link"): j for j in robot.findall("joint")}
    flange = _zero_joint_pose(joints, "hongik_flange")
    parts = {"hongik_eoat_bracket_link": 1.5, "hongik_eoat_scanner_link": 1.5, "hongik_torch_body_link": .5}
    weighted = np.zeros(3)
    for link, mass in parts.items():
        inertial = robot.find(f"link[@name='{link}']/inertial")
        assert float(inertial.find("mass").get("value")) == mass
        center = np.fromstring(inertial.find("origin").get("xyz"), sep=" ")
        weighted += mass * (np.linalg.solve(flange, _zero_joint_pose(joints, link)) @ [*center, 1.])[:3]
        values = inertial.find("inertia").attrib
        tensor = [[float(values[f"i{''.join(sorted((a, b)))}"]) for b in "xyz"] for a in "xyz"]
        eigenvalues = np.linalg.eigvalsh(tensor)
        assert 0. < eigenvalues[0] and eigenvalues[2] <= eigenvalues[:2].sum()
    np.testing.assert_allclose(weighted / sum(parts.values()), [.002370087, -.002831760, .099004266], atol=1e-9)


def test_all_model_meshes_resolve_to_verified_local_assets():
    robot = _robot()
    for mesh in robot.findall(".//mesh"):
        prefix = "package://construct_description/"
        assert mesh.get("filename").startswith(prefix)
        assert (DESCRIPTION / mesh.get("filename")[len(prefix):]).is_file()
    manifest = json.loads((DESCRIPTION / "config/hongik_v5_model.json").read_text())
    for key in ("imported_assets_sha256", "derived_assets_sha256"):
        for relative, expected in manifest[key].items():
            assert hashlib.sha256((DESCRIPTION / relative).read_bytes()).hexdigest() == expected


def test_eoat_visual_has_no_duplicate_wire_or_dust_plate():
    folder = DESCRIPTION / "meshes_0528/hongik_eoat2"
    source = (folder / "eoat2_visual.STL").read_bytes()
    derived = (folder / "eoat2_visual_no_wire.STL").read_bytes()
    source_count = struct.unpack_from("<I", source, 80)[0]
    count = struct.unpack_from("<I", derived, 80)[0]
    assert source_count - count == 48 + 12
    assert len(derived) == 84 + 50 * count
    plate_start = 84 + 50 * 37730
    plate_end = plate_start + 50 * 12
    assert derived[84:] == source[84:plate_start] + source[plate_end:-50 * 48]
    mesh = _robot().find("link[@name='hongik_eoat_base_link']/visual/geometry/mesh")
    assert mesh.get("filename").endswith("/eoat2_visual_no_wire.STL")


def test_dust_plate_meets_both_mounting_faces_and_covers_locating_bosses():
    robot = _robot()
    bracket = robot.find("link[@name='hongik_eoat_bracket_link']")
    plate_name = "hongik_eoat_dust_plate"
    visual = bracket.find(f"visual[@name='{plate_name}']")
    collision = bracket.find(f"collision[@name='{plate_name}']")
    assert visual.find("origin").attrib == collision.find("origin").attrib
    assert visual.find("geometry/box").attrib == collision.find("geometry/box").attrib
    assert collision.find("origin").get("rpy") == "0 0 0"
    centre = np.fromstring(collision.find("origin").get("xyz"), sep=" ")
    size = np.fromstring(collision.find("geometry/box").get("size"), sep=" ")
    low, high = centre - size / 2, centre + size / 2
    np.testing.assert_allclose(size, [0.165, 0.035, 0.005])

    folder = DESCRIPTION / "meshes_0528/hongik_eoat2"
    bracket_mesh = (folder / "eoat2_bracket_collision_no_dust_plate.STL").read_bytes()
    original = (folder / "eoat2_bracket_collision.STL").read_bytes()
    assert bracket_mesh[84:] == original[84:-50 * 12]
    assert bracket.find("collision/geometry/mesh").get("filename").endswith(
        "/eoat2_bracket_collision_no_dust_plate.STL"
    )

    def vertices(stl, start, end):
        records = np.frombuffer(stl, dtype=np.dtype({
            "names": ["vertices"], "formats": [("<f4", (3, 3))],
            "offsets": [12], "itemsize": 50,
        }), offset=84)
        return records["vertices"][start:end].reshape(-1, 3)

    # The mounting bracket and original scanner base plate retain their CAD coordinates.
    mounting = vertices(bracket_mesh, 29534, 35038)
    scanner = (folder / "eoat2_scanner_collision.STL").read_bytes()
    scanner_base = vertices(scanner, 71998, 72262)
    bosses = mounting[mounting[:, 2] > low[2] + 1e-6]
    assert len(bosses) > 0
    assert np.all(bosses >= low) and np.all(bosses < high)
    np.testing.assert_allclose(bosses[:, 2].max(), 0.057, atol=1e-8)
    np.testing.assert_allclose(mounting[mounting[:, 2] <= low[2] + 1e-6, 2].max(), low[2], atol=1e-8)
    np.testing.assert_allclose(scanner_base[:, 2].min(), high[2], atol=1e-8)


def test_hbeam_has_cad_scale_and_preserves_workpiece_footprint():
    robot = _robot()
    fixture = robot.find("link[@name='hongik_hbeam_link']")
    vertices = []
    for mesh in fixture.findall("collision/geometry/mesh"):
        assert mesh.get("scale") == "0.001 0.001 0.001"
        path = DESCRIPTION / mesh.get("filename").removeprefix("package://construct_description/")
        data = path.read_bytes()
        count = struct.unpack_from("<I", data, 80)[0]
        assert len(data) == 84 + 50 * count
        for i in range(count):
            vertices.extend(np.array(struct.unpack_from("<12f", data, 84 + i * 50)[3:]).reshape(3, 3) * 0.001)
    bounds = np.array([np.min(vertices, axis=0), np.max(vertices, axis=0)])
    np.testing.assert_allclose(bounds, [[0, 0, 0], [1.03, 0.8, 1.516]], atol=1e-6)
    joints = {j.find("child").get("link"): j for j in robot.findall("joint")}
    world_from_model = _zero_joint_pose(joints, "hongik_hbeam_link")
    centre = world_from_model @ [*(bounds.mean(axis=0)[:2]), 0, 1]
    np.testing.assert_allclose(centre[:3], [0.005744, -1.95, 0], atol=1e-6)
    # MODEL -y points back toward the robot at World y=0.
    assert (world_from_model[:3, :3] @ [0, -1, 0])[1] > 0.999
    assert robot.find("link[@name='testbed_link']/collision") is None
    assert len(fixture.findall("collision/geometry/box")) == 28


def test_hbeam_plate_thicknesses_match_1g_and_3g():
    fixture = _robot().find("link[@name='hongik_hbeam_link']")
    vertices_dtype = np.dtype({"names": ["vertices"], "formats": [("<f4", (3, 3))],
                               "offsets": [12], "itemsize": 50})
    limits = {
        "PLATE_WELD_REPL_H1_1_462_10T": (2, 1003, 1013),
        "PLATE_905_10T": (2, 1003, 1013),
        "PLATE_WELD_REPL_V1_1_B_193": (2, 993, 1003),
        "PLATE_WELD_REPL_V2_3_638": (1, 396, 404),
        "PLATE_937": (1, 396, 404),
        "PLATE_WELD_REPL_V1_3_611": (1, 404, 415),
    }
    for name, (axis, lower, upper) in limits.items():
        visual = fixture.find(f"visual[@name='{name}']/geometry/mesh")
        collision = fixture.find(f"collision[@name='{name}']/geometry/mesh")
        assert visual.attrib == collision.attrib
        relative = visual.get("filename").removeprefix("package://construct_description/")
        records = np.frombuffer((DESCRIPTION / relative).read_bytes(), dtype=vertices_dtype, offset=84)
        points = records["vertices"].reshape(-1, 3)
        coords = points[:, axis]
        np.testing.assert_allclose([coords.min(), coords.max()], [lower, upper], rtol=0, atol=1e-6)
        if name == "PLATE_WELD_REPL_H1_1_462_10T":
            lo = points[coords == lower, 0].min()
            hi = points[coords == upper, 0].min()
            np.testing.assert_allclose(lo, 215.6332, rtol=0, atol=1e-4)
            # The delivered bevel tessellation has slight variation along the groove.
            bevel_deg = np.rad2deg(np.arctan((hi - lo) / (upper - lower)))
            np.testing.assert_allclose(bevel_deg, 29.312, rtol=0, atol=0.25)


def test_v5_collision_matrix_checks_workpiece_and_keeps_the_hose_exceptions():
    robot = _robot()
    semantic = ET.parse(ROOT / "construct_moveit_config/config/construct_robot_0528_hongik_v5.srdf").getroot()
    assert robot.get("name") == semantic.get("name")
    excluded = {frozenset((e.get("link1"), e.get("link2"))) for e in semantic.findall("disable_collisions")}
    assert len(excluded) == len(semantic.findall("disable_collisions"))
    # Rigid tool parts may overlap. The shared H-beam scan separately enforces the moving-wrist checks.
    rigid = {
        "hongik_eoat_bracket_link", "hongik_eoat_scanner_link", "hongik_torch_body_link",
        "hongik_gas_nozzle_link", "hongik_contact_tip_link", "hongik_torch_cable",
        "hongik_welding_wire_link", "right_manipulator_link6",
    }
    assert {frozenset(pair) for pair in itertools.combinations(rigid, 2)} <= excluded
    for wrist in ("right_manipulator_link3", "right_manipulator_link4", "right_manipulator_link5"):
        assert frozenset(("hongik_torch_cable", wrist)) in excluded
    assert all("hongik_hbeam_link" not in pair for pair in excluded)


def test_launch_selects_matching_v5_files_and_preserves_v4_default():
    path = ROOT / "construct_moveit_config/launch/moveit.launch.py"
    tree = ast.parse(path.read_text())
    table = next(
        ast.literal_eval(node.value) for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "ROBOT_MODEL_FILES" for t in node.targets)
    )
    for version in ("v4", "v5"):
        for file in table[f"hongik_{version}"]:
            assert (ROOT / "construct_moveit_config" / file).is_file()
    declaration = next(
        call for call in ast.walk(tree)
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
        and call.func.id == "DeclareLaunchArgument" and call.args
        and isinstance(call.args[0], ast.Constant) and call.args[0].value == "robot_model"
    )
    assert next(ast.literal_eval(k.value) for k in declaration.keywords if k.arg == "default_value") == "hongik_v4"
