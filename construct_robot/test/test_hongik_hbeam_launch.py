"""Exercise the H-beam model construction without starting any controllers."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import xacro
import yaml


MOVEIT = Path(__file__).parents[2] / "construct_moveit_config"


@pytest.fixture
def launch_module():
    spec = importlib.util.spec_from_file_location("hbeam_moveit_launch", MOVEIT / "launch/moveit.launch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def robot_xml(*, mock):
    mappings = {f"use_fake_{side}_hardware": str(mock).lower() for side in ("left", "right", "head")}
    return xacro.process_file(str(MOVEIT / "config/construct_robot_0528_hongik_v5.urdf.xacro"),
                              mappings=mappings).toxml()


def test_dynamic_scene_keeps_beam_placement_frame_and_wire(launch_module):
    xml = robot_xml(mock=True)
    original = ET.fromstring(xml)
    dynamic = ET.fromstring(launch_module._hbeam_robot_description(xml, ""))
    beam = "link[@name='hongik_hbeam_link']"
    assert original.find(f"{beam}/visual") is not None
    assert original.find(f"{beam}/collision") is not None
    assert dynamic.find(beam) is not None
    assert dynamic.find(f"{beam}/visual") is None
    assert dynamic.find(f"{beam}/collision") is None
    placement = "joint[child]"
    old_joint = next(j for j in original.findall(placement) if j.find("child").get("link") == "hongik_hbeam_link")
    new_joint = dynamic.find(f"joint[@name='{old_joint.get('name')}']")
    assert ET.tostring(new_joint) == ET.tostring(old_joint)
    wire = "link[@name='hongik_welding_wire_link']/collision/geometry/cylinder"
    assert dynamic.find(wire).get("length") == "0.018"


def test_hbeam_wire_override_matches_the_development_wire_and_preserves_robot_joints(launch_module):
    from construct_robot.application.hongik_hbeam_development import _require_live_wire

    xml = robot_xml(mock=False)
    baseline = ET.fromstring(xml)
    wire = np.array([0., 0., .020])
    with pytest.raises(ValueError, match=r"와이어 충돌 모델 18 mm.*Connection 탭 와이어 20 mm"):
        _require_live_wire(baseline, wire, .0005)
    adjusted = ET.fromstring(launch_module._with_wire_stickout(xml, "20"))
    _require_live_wire(adjusted, wire, .0005)
    for kind in ("visual", "collision"):
        element = adjusted.find(f"link[@name='hongik_welding_wire_link']/{kind}")
        assert float(element.find("geometry/cylinder").get("length")) == .020
        assert np.fromstring(element.find("origin").get("xyz"), sep=" ")[2] == .010
    for name in ("hongik_wire_tip_joint", "hongik_weld_joint"):
        assert adjusted.find(f"joint[@name='{name}']/origin").get("xyz") == "0 0 0.02"
    tip_joints = {"hongik_wire_tip_joint", "hongik_weld_joint"}
    for old, new in zip(baseline.findall("joint"), adjusted.findall("joint"), strict=True):
        if old.get("name") not in tip_joints:
            assert ET.tostring(old) == ET.tostring(new)


def test_web_collision_placement_moves_only_the_observed_joint_parts(tmp_path, monkeypatch):
    from construct_robot.application import hbeam_collision as collision

    weld = collision.weld
    joint = "PLATE_WELD_REPL_V2_3_638"
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 2., 0.], [0., 0., 3.]]) * .01
    model = weld._save(tmp_path / "design.json", {
        "joints": {"web": {"root_line_m": [[0., 0., .3], [0., 0., 0.]],
                           "normal_model": [0., -1., 0.], "piece_ids": [joint]}},
        "pieces": [{"id": joint, "vertices_m": vertices.tolist()}],
    })
    spec = weld._save(tmp_path / "joint.json", {"id": "web", "scene": {
        "model": weld.source_record(model), "joint_pieces": [joint],
    }})
    ref = tmp_path / "test-scan/LAB_HBEAM_RESULT.json"
    archive = ref.parent / "robot/robot_description.urdf"
    archive.parent.mkdir(parents=True)
    xml = ET.tostring(ET.fromstring(robot_xml(mock=False)), encoding="unicode")
    archive.write_text(xml)
    weld_reference = tmp_path / "web/weld_reference.json"
    weld_reference.parent.mkdir()
    weld_reference.touch()
    fit_path = tmp_path / "fit.json"
    fit_path.touch()
    paths = SimpleNamespace(fit=fit_path, reference=ref, wire=np.array([0., 0., .020]))
    monkeypatch.setattr(weld, "calibration_files", lambda *_: paths)
    touch = np.eye(4)
    touch[:3, 3] = [0., 0., .003]
    monkeypatch.setattr(weld, "load_fit", lambda *_: (paths, {"base_from_scan": touch.tolist()}))
    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    shift = np.array([.010, -.009, .008])
    declared = collision.fixed_transform(ET.fromstring(xml), "World", collision.MODEL_FRAME)
    monkeypatch.setattr(weld, "_scan", lambda *_: SimpleNamespace(path=ref, world_from_base=declared,
        request={"joint_spec": weld.source_record(spec)}, measured={
            "centerline": {"station_axis": [0., 0., -1.], "n": [1., 0., 0.]},
            "fitted_scene": [{"id": joint, "V": (vertices @ rotation.T + shift)[::-1].tolist()}],
        }))

    adjusted, reference, pieces = collision.web_collision_model(xml, tmp_path)
    assert reference == "test-scan" and pieces == (joint,)
    original, planned = ET.fromstring(xml), ET.fromstring(adjusted)
    for kind in ("collision", "visual"):
        beam = f"link[@name='hongik_hbeam_link']/{kind}"
        for before, after in zip(original.findall(beam), planned.findall(beam), strict=True):
            if before.get("name") == joint:
                assert np.fromstring(after.find("origin").get("xyz"), sep=" ") == pytest.approx(shift + touch[:3, 3])
                assert np.fromstring(after.find("origin").get("rpy"), sep=" ") == pytest.approx([0., 0., np.pi / 2.])
            else:
                assert ET.tostring(before) == ET.tostring(after)
    assert [ET.tostring(j) for j in original.findall("joint")] == [ET.tostring(j) for j in planned.findall("joint")]
    wire = "link[@name='hongik_welding_wire_link']/collision/geometry/cylinder"
    assert float(planned.find(wire).get("length")) == .020
    assert archive.read_text() == xml


def test_reference_seeds_named_mock_joints_and_rejects_real_plugins(launch_module, tmp_path):
    reference = tmp_path / "reference.yaml"
    names = [f"right_manipulator_joint{i}" for i in range(6, 0, -1)]
    positions = [0.3, 0.2, 0.1, -0.1, -0.2, -0.3]
    reference.write_text(yaml.safe_dump({"schema": "hongik.cell_reference_posture/1",
                                         "joint_names": names, "joints_rad": positions}))
    seeded = ET.fromstring(launch_module._hbeam_robot_description(robot_xml(mock=True), reference))
    for name, position in zip(names, positions):
        joint = seeded.find(f"ros2_control/joint[@name='{name}']")
        assert float(joint.findtext("param[@name='initial_position']")) == position
        assert float(joint.findtext("state_interface[@name='position']/param[@name='initial_value']")) == position
    with pytest.raises(ValueError, match="all hardware to use GenericSystem"):
        launch_module._hbeam_robot_description(robot_xml(mock=False), reference)

    shared = ET.fromstring(launch_module._hbeam_robot_description(robot_xml(mock=True), reference, dynamic_scene=False))
    beam = "link[@name='hongik_hbeam_link']"
    assert shared.find(f"{beam}/visual") is not None
    assert shared.find(f"{beam}/collision") is not None


def test_the_hbeam_model_switch_reads_the_config_and_strips_only_the_geometry(launch_module, tmp_path):
    """Operator 2026-11-24 "h형강 urdf에 이제 off": config/hbeam_model.yaml enabled: false -> moveit.launch hbeam_model
    off -> the beam's visual + collision left out, its placed frame kept."""
    spec = importlib.util.spec_from_file_location(
        "weld_gui_launch", Path(__file__).parents[1] / "launch/weld_action_gui.launch.py")
    gui = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gui)
    config = tmp_path / "hbeam_model.yaml"
    assert gui.hbeam_model_setting("auto", config) == "on"                 # no file: as before
    config.write_text("enabled: false\n")
    assert gui.hbeam_model_setting("auto", config) == "off"
    assert gui.hbeam_model_setting("on", config) == "on"
    with pytest.raises(RuntimeError):
        gui.hbeam_model_setting("maybe", config)
    names = [a.name for a in launch_module.generate_launch_description().entities if hasattr(a, "name")]
    assert "hbeam_model" in names
    placement = None                                    # the stripped geometry alone (placement: tests above)
    xml = ("<robot name='r'><link name='testbed_link'/><link name='hongik_hbeam_link'><visual><geometry><box size='1 1 1'/>"
           "</geometry></visual><collision><geometry><box size='1 1 1'/></geometry></collision></link>"
           "<joint name='hongik_hbeam_joint' type='fixed'><origin xyz='0 0 0' rpy='0 0 0'/><parent link='testbed_link'/>"
           "<child link='hongik_hbeam_link'/></joint></robot>")
    hidden = ET.fromstring(launch_module._hbeam_robot_description(xml, "", dynamic_scene=True, placement=placement))
    beam = "link[@name='hongik_hbeam_link']"
    assert hidden.find(beam) is not None and hidden.find(f"{beam}/visual") is None
    assert hidden.find(f"{beam}/collision") is None
