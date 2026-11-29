"""Computed H-beam scan targets and persisted teaching postures."""

from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import yaml

from construct_robot.application import hbeam_sense_poses as sp


def _yaw180(x, y, z):
    T = np.eye(4)
    T[:3, :3] = np.diag([-1.0, -1.0, 1.0])
    T[:3, 3] = (x, y, z)
    return T


def test_the_optical_axis_hits_the_groove_inside_each_end_at_the_standoff():
    base_model = _yaw180(0.3632, -1.0797, -0.1812)
    world_base = np.eye(4)
    world_base[:3, 3] = (0.0, -0.5, 0.33)
    ref = np.eye(4)
    ref[:3, :3] = np.array([[-0.8706, 0.4919, -0.0071], [0.2478, 0.4259, -0.8702], [-0.4250, -0.7594, -0.4927]])
    u, _s, vt = np.linalg.svd(ref[:3, :3])
    ref[:3, :3] = u @ vt                                                          # orthonormal
    ee_opt = np.eye(4)
    ee_opt[:3, 3] = (0.012, -0.2, 0.15)
    for which in ("s", "e"):
        candidates = sp.candidate_tcp_poses(which, base_model, world_base, ee_opt, ref)
        assert [c[0] for c in candidates] == list(sp.STANDOFFS_M[which])
        target_model = sp.laser_target_model(which)
        assert abs(target_model[1] - sp.END_Y_M[which]) == pytest.approx(sp.INSIDE_M)
        for standoff, world_ee, hit in candidates:
            world_opt = world_ee @ ee_opt
            np.testing.assert_allclose(world_opt[:3, :3], ref[:3, :3], atol=1e-12)    # the operator's scanner attitude
            np.testing.assert_allclose(world_opt[:3, 3] + world_opt[:3, 2] * standoff, hit, atol=1e-12)
            np.testing.assert_allclose(hit, (world_base @ base_model @ np.r_[target_model, 1.0])[:3], atol=1e-12)


@pytest.mark.parametrize("position, joint", [("1G", "top_flange"), ("3G", "web")])
def test_scan_postures_save_reference_and_endpoints_by_joint_name(tmp_path, monkeypatch, position, joint):
    monkeypatch.setattr(sp, "teaching_config_dir", lambda: tmp_path / "config")
    session = tmp_path / "session"
    folder = session / joint
    folder.mkdir(parents=True)
    names = [f"right_manipulator_joint{i}" for i in range(6, 0, -1)]
    ref = folder / "cell_reference_posture.yaml"
    ref.write_text(yaml.safe_dump({"joint_names": names, "joints_rad": [6, 5, 4, 3, 2, 1], "time": "01:00"}))
    profile = lambda angle: {"time": "01:01", "point_source": "line centre", "joint_state":
                             {"joint_names": names, "joints_rad": [6, 5, 4, 3, 2, angle]}}
    teach = folder / "kiro_teach.yaml"
    teach.write_text(yaml.safe_dump({"position": position, "time": "01:02", "start": profile(.1), "end": profile(.2),
                                    "plate_normal": {"measured": False},
                                    "reference_posture": {"sha256": sha256(ref.read_bytes()).hexdigest()}}))
    path = sp.save_scan_postures(session, position)
    data = sp.load_scan_postures(position)
    assert data["session_joint"] == joint
    assert not data["plate_normal_measured"]
    assert list(data["poses"]) == list(sp.SCAN_POSTURE_ROLES)
    assert data["poses"]["reference"]["joint_state"]["positions_rad"] == [1, 2, 3, 4, 5, 6]
    assert data["poses"]["start"]["joint_state"]["positions_rad"][0] == .1
    assert data["poses"]["end"]["joint_state"]["positions_rad"][0] == .2
    assert data["sources"]["teach"]["sha256"] == sha256(teach.read_bytes()).hexdigest()

    placement = {"lab_teach_placement": {"teach_file": data["sources"]["teach"]}}
    assert sp.scan_reference_override(joint, ref, placement) is None
    original_reference = ref.read_bytes()
    sp.set_scan_posture(position, "reference", names, [0.6, -0.5, 0.4, 0.3, 0.2, 0.1])
    effective = sp.scan_reference_override(joint, ref, placement)
    assert effective["schema"] == "hongik.cell_reference_posture/1"
    assert effective["joint_names"] == list(reversed(names))
    assert effective["joints_rad"] == [0.1, 0.2, 0.3, 0.4, -0.5, 0.6]
    assert ref.read_bytes() == original_reference
    assert sp.scan_reference_override(joint, ref.with_name("a_different_reference.yaml"), placement) is None
    assert sp.scan_reference_override(joint, ref, {"lab_teach_placement": {"teach_file": {}}}) is None

    before = path.read_bytes()
    ref.write_text(ref.read_text() + "\n# another reference capture\n")
    assert sp.scan_reference_override(joint, ref, placement) is None
    if position == "1G":
        new_placement = {"lab_teach_placement": {"teach_file": {"path": str(teach), "sha256": "new-optical-teach"}}}
        saved = sp.scan_reference_override(joint, ref, new_placement, use_saved_reference=True)
        assert saved["joints_rad"] == [0.1, 0.2, 0.3, 0.4, -0.5, 0.6]
        assert saved["job"] == str(teach)
    with pytest.raises(ValueError, match="different saves"):
        sp.save_scan_postures(session, position)
    assert path.read_bytes() == before


def test_a_scan_posture_can_be_set_from_the_current_posture_keeping_the_others(tmp_path, monkeypatch):
    """Operator 2026-11-23: 'the current posture is the 3G scan reference posture'."""
    import yaml as _yaml
    from construct_robot.application import hbeam_sense_poses as sp
    monkeypatch.setattr(sp, "teaching_config_dir", lambda: tmp_path)
    names = [f"right_manipulator_joint{i}" for i in range(1, 7)]
    sp.set_scan_posture("3G", "start", names, [0.1] * 6)
    sp.set_scan_posture("3G", "end", names, [0.2] * 6)
    path = sp.set_scan_posture("3G", "reference", list(reversed(names)), [0.6, 0.5, 0.4, 0.3, 0.2, 0.1])
    doc = sp.load_scan_postures("3G")
    assert doc["poses"]["reference"]["joint_state"]["positions_rad"] == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    assert doc["poses"]["start"]["joint_state"]["positions_rad"] == [0.1] * 6
    assert _yaml.safe_load(path.read_text())["session_joint"] == "web"
    import pytest as _pytest
    with _pytest.raises(ValueError):
        sp.set_scan_posture("3G", "middle", names, [0.0] * 6)


def test_import_newer_scan_ends_preserves_the_current_reference_and_joint_winding(tmp_path, monkeypatch):
    from datetime import datetime

    monkeypatch.setattr(sp, "teaching_config_dir", lambda: tmp_path / "config")
    files = sp.HBeamFiles(tmp_path / "session", "web")
    files.work.mkdir(parents=True)
    names = [f"right_manipulator_joint{i}" for i in range(1, 7)]
    old_time = "2026-11-23T01:02:00+09:00"
    row = {"joint_names": names, "joints_rad": [-1.] * 6, "time": old_time}
    files.reference.write_text(yaml.safe_dump(row))
    teach = dict(position="3G", time=old_time, plate_normal={"measured": True},
                 reference_posture={"sha256": sha256(files.reference.read_bytes()).hexdigest()})
    for role in ("start", "end"):
        teach[role] = dict(time=old_time, point_source="line centre", joint_state=row)
    files.teach.write_text(yaml.safe_dump(teach))
    path = sp.save_scan_postures(files.session, "3G")
    sp.set_scan_posture("3G", "reference", names, [-.5] * 6,
                        now=datetime.fromisoformat("2026-11-23T03:00:00+09:00"))
    updated_time = "2026-11-23T02:00:00+09:00"
    for role in ("start", "end"):
        teach[role].update(time=updated_time, joint_state=dict(row, joints_rad=[2. * np.pi - .9] * 6))
    files.teach.write_text(yaml.safe_dump(dict(teach, time=updated_time)))

    sp.save_scan_postures(files.session, "3G", newest_only=True)
    poses = sp.load_scan_postures("3G")["poses"]
    assert poses["reference"]["joint_state"]["positions_rad"] == [-.5] * 6
    for role in ("start", "end"):
        assert poses[role]["recorded"] == updated_time
        assert poses[role]["joint_state"]["positions_rad"] == pytest.approx([-.9] * 6)
    current = path.read_bytes()
    sp.save_scan_postures(files.session, "3G", newest_only=True)
    assert path.read_bytes() == current


def test_saved_3g_teaching_is_independent_of_the_optical_teach_capture(tmp_path, monkeypatch):
    pytest.importorskip("scan_l0.arm_configuration")
    monkeypatch.setattr(sp, "teaching_config_dir", lambda: tmp_path)
    names = [f"right_manipulator_joint{i}" for i in range(1, 7)]
    joints_deg = {
        "reference": [276.03, 65.86, 134.92, 7.92, -112.58, -81.87],
        "start": [258.32, 85.74, 103.19, -10.59, -100.76, -86.36],
        "end": [258.32, 65.72, 118.27, -10.46, -95.90, -85.45],
    }
    for role, positions in joints_deg.items():
        path = sp.set_scan_posture("3G", role, names[::-1], np.deg2rad(positions[::-1]))
    before = path.read_bytes()
    root = Path(__file__).resolve().parents[2]
    robot = ET.parse(root / "construct_description/urdf_0528/construct_robot_0528_hongik_v5.urdf").getroot()
    placement = {
        "frame": "robot_base_link", "reference_points_m": {"a": [0, 0, 0.6], "b": [0, 0, 0.3]},
        "lab_teach_placement": {"teach_file": {"path": "new_optical_teach.yaml", "sha256": "different"}},
    }
    effective = sp.scan_teaching_reference(placement, robot, "hongik_eoat_base_link")
    teaching = effective["hbeam_scan_teaching"]

    assert effective["job"] == "new_optical_teach.yaml"
    assert effective["joints_deg"] == joints_deg["reference"]
    assert teaching["joint_names"] == names
    for role, positions in joints_deg.items():
        np.testing.assert_allclose(teaching["poses"][role]["joints_rad"], np.deg2rad(positions))
    assert (teaching["first_direction"], teaching["tool_yaw_along_SE"], teaching["wrist_family"]) == ("E->S", -1, "w2neg")
    assert teaching["preset"]["sha256"] == sha256(before).hexdigest()
    assert path.read_bytes() == before


def test_only_ordinary_web_scan_uses_saved_3g_teaching():
    assert sp.scan_teaching_applies(SimpleNamespace(joint="web"))
    assert not sp.scan_teaching_applies(SimpleNamespace(joint="top_flange"))
    for field in ("p1_baseline", "completed_pass", "view_of", "arm_configuration"):
        assert not sp.scan_teaching_applies(SimpleNamespace(joint="web", **{field: "explicit"}))
