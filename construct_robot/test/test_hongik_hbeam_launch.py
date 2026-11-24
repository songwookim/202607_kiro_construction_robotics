"""Exercise the H-beam model construction without starting any controllers."""

import importlib.util
from pathlib import Path
import xml.etree.ElementTree as ET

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
