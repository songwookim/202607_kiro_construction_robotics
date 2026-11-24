"""The post-P1 correction consumes touch-verified geometry and observed bead support."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from construct_robot.application.hbeam_p2_rescan import (
    freeze_baseline, load_p2, make_report, touch_baseline, validate_rescan_request,
)
from construct_robot.application.hbeam_sensing import write_report
from construct_robot.application.hbeam_weld_reference import SCHEMA, scan_frame, source_record
from construct_robot.application.pass_postures import POSTURE_STATES


@pytest.fixture
def rescan(tmp_path):
    pre, post = (tmp_path / name for name in ("pre", "post"))
    links = '<robot name="test"><link name="World"/><link name="base"/><joint name="fixed" type="fixed">' \
            '<parent link="World"/><child link="base"/><origin xyz="0.1 0.2 0.3"/></joint></robot>'
    for run in (pre, post):
        (run / "robot").mkdir(parents=True)
        (run / "robot/robot_description.urdf").write_text(links)
        (run / "ends").mkdir()
    result = pre / "LAB_HBEAM_RESULT.json"
    write_report(result, {"joint": "web", "run_dir": str(pre), "capture": {"status": "OK"}})
    joint = pre / "joint_spec.json"
    write_report(joint, dict(id="web", scene={"model": {"id": "fixture"}}, groove={"kind": "single_bevel"}, length_mm=290.,
                             rough=dict(sigma_along_m=.003, sigma_across_m=.002, sigma_normal_m=.001, tilt_sigma_rad=.01)))
    wire = np.eye(4)
    wire[2, 3] = 18
    request = dict(stage="pre_weld", base_frame="base", tcp_frame="tcp", captures=["pre_capture"],
                   joint_spec=source_record(joint), tcp_from_wire_mm=wire.tolist(), wire={"length_mm": 18.})
    write_report(pre / "ends/request.json", request)
    estimate = pre / "ends/end_estimate.json"
    write_report(estimate, dict(frame="base", touch_ready=True, endpoints_ready=False,
                                task_ends={"S": {"point_base_mm": [0, 0, 0]}, "E": {"point_base_mm": [290, 0, 0]}}))
    measured = pre / "ends/measured_joint.json"
    write_report(measured, dict(joint_id="web", frame="base", endpoints_ready=False,
                                ends={"S": {"observed": False}, "E": {"observed": True}},
                                centerline={"u": [1, 0, 0], "n": [0, 0, 1]}, provenance={"raw": []},
                                surfaces=[{"role": "floor", "residual_p90_m": .0004}]))

    model_hash = source_record(pre / "robot/robot_description.urdf")["sha256"]
    records = pre / "gui_touches.yaml"
    records.write_text("test: two touches\n")
    C = np.eye(4)
    C[:3, 3] = [.004, -.002, .001]
    correction = dict(schema="hongik.lab_hbeam_touch_correction/2", joint="web", frame="base", tcp_frame="tcp",
                      wire_mm=18., C_base_m=C.tolist(), robot_model_sha256=model_hash,
                      points=[dict(end=end, record={"label": label}) for end, label in zip(("S", "E"), ("end_a", "end_b"))],
                      records=dict(source_record(records), robot_description_sha256=model_hash),
                      reference_scan=dict(result=source_record(result), measured_joint=source_record(measured),
                                          touch_candidate=source_record(estimate)))
    write_report(pre / "gui_correction.json", correction)

    taught = {name: {"position_m": [.22, .202, .285], "orientation_xyzw": [0., 0., 0., 1.]} for name in POSTURE_STATES}
    taught["weld_end"]["position_m"] = [.37, .202, .285]
    taught["weld_start_wait"]["position_m"] = [.22, .202, .265]
    taught["weld_goal_wait"]["position_m"] = [.37, .202, .265]
    saved = {"states": {name: dict(tcp_pose_world=dict(position_m=dict(zip("xyz", pose["position_m"])),
                                                     orientation_xyzw=dict(zip("xyzw", pose["orientation_xyzw"]))),
                                  joint_state=dict(names=["j1"], positions_rad=[0.])) for name, pose in taught.items()}}
    (tmp_path / "p2.yaml").write_text(yaml.safe_dump(saved))
    reference = tmp_path / "references.yaml"
    reference.write_text(yaml.safe_dump(dict(schema=SCHEMA, scan_reference=scan_frame(pre),
                                             passes={index: dict(posture_file="p2.yaml", taught_tcp_world={
                                                 "start": taught["weld_start"], "goal": taught["weld_end"]}) for index in (1, 2)})))
    return pre, post, request, reference, C


def test_post_p1_registration_uses_a_frozen_touch_baseline(rescan):
    pre, post, request, reference, C = rescan
    result = pre / "LAB_HBEAM_RESULT.json"
    frozen = freeze_baseline(result, post, reference)
    programme = json.loads(Path(frozen["previous"]).read_text())
    assert len(programme["passes"]) == 2
    assert np.asarray(programme["passes"][1]["start_tcp_pose_base_mm"])[:3, 3] == pytest.approx([116, 4, -16])
    # A touch-ready baseline can support paired registration without upgrading the original estimate.
    assert json.loads(Path(programme["measured_joint_file"]).read_text())["endpoints_ready"]
    assert not json.loads((pre / "ends/measured_joint.json").read_text())["endpoints_ready"]
    req = {**request, **frozen, "captures": ["post_capture"]}
    validate_rescan_request(req, frozen["p1_rescan"])
    with pytest.raises(ValueError, match="separate post-P1 acquisition"):
        validate_rescan_request({**req, "captures": ["pre_capture"]}, frozen["p1_rescan"])
    (pre / "gui_touches.yaml").write_text("edited")
    with pytest.raises(ValueError, match="two-end touch"):
        touch_baseline(result)
    with pytest.raises(ValueError, match="Source changed"):
        validate_rescan_request(req, frozen["p1_rescan"])


@pytest.mark.parametrize("height_mm,pre_height_m,lateral_m,accept", [
    (2.4, .0001, .001, True), (.2, 0., .001, False),
    (2.4, 0., .003, False), (7.9, .0078, .001, False),
])
def test_p2_delivery_preserves_wait_offset_and_requires_bead_at_aim(rescan, height_mm, pre_height_m, lateral_m, accept):
    pre, post, request, reference, C = rescan
    frozen = freeze_baseline(pre / "LAB_HBEAM_RESULT.json", post, reference)
    req = {**request, **frozen, "captures": ["post_capture"]}
    programme = json.loads(Path(frozen["previous"]).read_text())
    target = programme["passes"][1]
    for end in ("start", "goal"):
        target[f"{end}_tcp_pose_base_mm"][2][3] = height_mm - 18
    target["rescan_correction"] = {"ends": {end: dict(aim_lateral_m=lateral_m, lateral_used_m=.001,
                                                     surface_height_m=height_mm / 1000)
                                          for end in ("start", "goal")}}
    export = dict(status="ENDS_ESTIMATED", rescan_correction=dict(applied=True, next_pass_index=2),
                  passes=[target], rescan_registration={"rank": 6})
    surface = post / "ends/rescan_surface.npz"
    np.savez(surface, points_m=[[0, 0, .0024]], row=[0])
    report_path = post / "ends/p2_correction.json"
    measured = dict(rescan_surface=dict(source_record(surface), options={"lateral_bin_m": .0005}),
                    section_planes={"floor": {"N": [0, 0, 1], "c": 0.}})
    for name, doc in (("request", req), ("end_estimate", export), ("measured_joint", measured)):
        write_report(post / f"ends/{name}.json", doc)
    result = post / "LAB_HBEAM_RESULT.json"
    view = {"same": True}
    pre_heights = dict(start=pre_height_m, goal=pre_height_m)
    if not accept:
        with pytest.raises(ValueError, match="supported bead surface"):
            make_report(result, req, export, measured, view, pre_heights)
        return
    report = make_report(result, req, export, measured, view, pre_heights)
    assert report["states"]["weld_start"]["position_m"] == pytest.approx([.22, .202, .2854])
    assert report["states"]["weld_start_wait"]["position_m"] == pytest.approx([.22, .202, .2654])
    assert report["states"]["weld_wait"]["position_m"] == pytest.approx([.22, .202, .285])
    write_report(report_path, report)
    write_report(result, {"p2_correction": source_record(report_path)})
    assert load_p2(result)[1]["ends"]["start"]["above_backing_mm"] == pytest.approx(2.4)
    surface.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Source changed"):
        load_p2(result)
