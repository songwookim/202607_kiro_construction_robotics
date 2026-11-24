import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from construct_robot.application.hbeam_weld_reference import SCHEMA, compare


def test_3g_reference_keeps_each_pass_offset_when_registration_changes():
    baseline = dict(run="reference", design_id="web-design", groove={"kind": "square"},
                    nominal_length_mm=290, tcp_frame="tcp", observed_ends=["E"], world_from_joint=np.eye(4).tolist())
    root = dict(position_m=[0., .01, 0.], orientation_xyzw=[0., 0., 0., 1.])
    cap = dict(position_m=[0., .025, 0.], orientation_xyzw=[0., 0., 0., 1.])
    reference = dict(schema=SCHEMA, scan_reference=baseline, alignment_note="verify by touch", passes={
        1: dict(name="Root", weld_log={}, taught_tcp_world={"start": root}, recorded_weld_tcp_world={"start": root}),
        2: dict(name="Cap", weld_log={}, taught_tcp_world={"start": cap}, recorded_weld_tcp_world={"start": cap}),
    })
    new_frame = np.eye(4)
    new_frame[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    new_frame[:3, 3] = [.001, .002, .003]
    current = dict(baseline, run="new_scan", world_from_joint=new_frame.tolist())

    report = compare(reference, current)

    assert report["status"] == "REVIEW_REQUIRED"
    assert report["anchor_E_shift_joint_mm"] == {"along_s_to_e": 1., "across": 2., "normal": 3.}
    assert report["rotation_deg"] == pytest.approx(90.)
    root_pose = report["passes"]["1"]["taught_tcp_world"]["start"]
    cap_pose = report["passes"]["2"]["recorded_weld_tcp_world"]["start"]
    assert root_pose["position_m"] == pytest.approx([-.009, .002, .003])
    assert cap_pose["position_m"] == pytest.approx([-.024, .002, .003])
    assert Rotation.from_quat(root_pose["orientation_xyzw"]).as_euler("xyz", degrees=True) == pytest.approx([0., 0., 90.])
    with pytest.raises(ValueError, match="do not match"):
        compare(reference, dict(current, nominal_length_mm=140))
