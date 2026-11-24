"""Build H-beam pass targets for the checked, supervised arrival workflow."""

from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from construct_robot.application.hbeam_p2_rescan import load_p2
from construct_robot.application.hbeam_sensing import TOUCH_LABELS, current_correction, latest_touch_correction, read_report
from construct_robot.application.hbeam_weld_reference import source_record
from construct_robot.application.pass_postures import load_pass_posture_poses
from construct_robot.core.hbeam_placement import fixed_transform
from construct_robot.core.scan_reference import quat_matrix


NODES = {"start": "weld_start", "goal": "weld_end"}
WAIT_NODES = {"start": "weld_start_wait", "goal": "weld_goal_wait"}
POSITIONS = {"top_flange": "1G", "web": "3G"}


def pass_stop_distances(geometric_exit_m, requested_stop_mm, max_reach_m):
    """Keep a requested stop-short even when the nominal model needs no retreat."""
    stop_m = float(requested_stop_mm) / 1000.0
    if not np.isfinite(stop_m) or stop_m < 0.0:
        raise ValueError("목표 앞 정지 거리는 0 이상이어야 합니다.")
    approach_m = max(geometric_exit_m, stop_m)
    if approach_m > max_reach_m:
        raise ValueError("목표 앞 정지 거리가 와이어 축 방향 접근 범위를 벗어납니다.")
    return approach_m, stop_m


def read_source(record, path=None):
    path = Path(path or record["path"])
    if source_record(path) != {key: record[key] for key in ("path", "sha256")}:
        raise ValueError(f"접근 목표 입력이 변경되었습니다 ({path.name})")
    return read_report(path)


def estimated_pass(estimate, measured, request, run):
    """For a single observed end, place the programme on the touch-verified line."""
    if estimate.get("status") == "ENDS_ESTIMATED" and estimate.get("endpoints_ready"):
        return estimate
    if estimate.get("status") != "SENSING_INCOMPLETE" or estimate.get("touch_ready") is not True:
        raise ValueError("용접부 양끝 위치를 먼저 계산하세요.")
    from scan_l0.kiro_joint_delivery import export_estimate

    section = deepcopy(measured)
    section["endpoints_ready"] = True
    for end in ("S", "E"):
        entry = estimate["task_ends"][end]
        section["ends"][end]["point_m"] = (np.asarray(entry["point_base_mm"]) / 1000).tolist()
    return export_estimate(section, request, run / "ends")


def tcp(pose):
    transform = np.eye(4)
    transform[:3, :3] = quat_matrix(pose["orientation_xyzw"])
    transform[:3, 3] = pose["position_m"]
    if pose["group"] != "right_manipulator" or not np.isfinite(transform).all():
        raise ValueError("오른팔의 유효한 패스 교시 자세가 필요합니다.")
    return transform


def pass_offsets(root, other, wire_tcp_m, seam_axis):
    """Compare wire ends at the same seam station, even for different taught lengths."""
    wire = np.r_[wire_tcp_m, 1.0]
    p, q = ((tcp(root[name]) @ wire)[:3] for name in NODES.values())
    direction = q - p
    span = float(direction @ seam_axis)
    if not np.isfinite(span) or abs(span) < 0.001:
        raise ValueError("P1 교시 시작점과 끝점으로 패스 오프셋을 계산할 수 없습니다.")
    tips = {end: (tcp(other[name]) @ wire)[:3] for end, name in NODES.items()}
    offsets = {}
    for end, tip in tips.items():
        delta = tip - p
        offsets[end] = delta - direction * (float(delta @ seam_axis) / span)
    # A taught pass can run in either direction. Reverse the destination nodes when it does.
    other_span = float((tips["goal"] - tips["start"]) @ seam_axis)
    if abs(other_span) < 0.001:
        raise ValueError("P2 교시 시작점과 끝점에서 진행 방향을 확인할 수 없습니다.")
    return offsets, other_span * span < 0


def pass_arrival_inputs(result_path, node, number):
    """Return optical-frame inputs; the arrival planner applies A/B C to target and scene once."""
    if node not in NODES or number not in (1, 2):
        raise ValueError("P1 또는 P2와 start 또는 goal을 선택하세요.")
    result_path = Path(result_path).resolve(strict=True)
    run = result_path.parent
    result_source = source_record(result_path)
    result = read_report(result_path)
    joint = result["joint"]
    position = POSITIONS[joint]
    if result.get("dry_run") or result["capture"]["status"] != "OK" or Path(result["run_dir"]).resolve() != run:
        raise ValueError("선택한 조인트의 실제 스캔 결과가 필요합니다.")

    post = bool(result.get("p1_rescan"))
    if post:
        if number != 2 or joint != "web":
            raise ValueError("P1 후 재스캔에서는 3G P2만 접근할 수 있습니다.")
        target_source, report = load_p2(result_path)
        baseline = Path(report["baseline"])
        if saved := report.get("touch_correction"):
            correction_path = Path(saved["path"])
            correction = read_source(saved)
        else:
            correction_path = baseline.parent / "gui_correction.json"
            correction = current_correction(baseline)
            if correction:
                read_source(correction["reference_scan"]["result"], baseline)
    else:
        correction_path, correction = latest_touch_correction(result_path)
    if (not correction or correction.get("joint") != joint
            or len(correction["points"]) != 2
            or {point["end"] for point in correction["points"]} != {"S", "E"}
            or {point["record"]["label"] for point in correction["points"]} != set(TOUCH_LABELS)):
        raise ValueError("이 조인트와 스캔 조건에 맞는 A/B 두 끝점 보정을 먼저 계산하세요.")
    correction_source = source_record(correction_path)
    if correction != read_source(correction_source):
        raise ValueError("A/B 보정이 갱신되었습니다. 접근을 다시 계획하세요.")

    estimate = read_source(result.get("end_estimate") or result["touch_candidate"], run / "ends/end_estimate.json")
    measured = read_report(run / "ends/measured_joint.json")
    request = estimate["request"]
    base = request["base_frame"]
    robot = run / "robot/robot_description.urdf"
    if (estimate["frame"] != base or measured["frame"] != base or measured["joint_id"] != joint
            or correction["frame"] != base or correction["tcp_frame"] != request["tcp_frame"]
            or source_record(robot)["sha256"] != correction["robot_model_sha256"]):
        raise ValueError("스캔, 터치 보정, 로봇의 좌표계 또는 TCP가 일치하지 않습니다.")
    wire = np.asarray(request["tcp_from_wire_mm"], dtype=float)[:3, 3] / 1000
    length_mm = float(request["wire"]["length_mm"])
    if not np.allclose(wire, [0, 0, length_mm / 1000], rtol=0, atol=1e-9) or length_mm <= 0:
        raise ValueError("접근에 사용하는 와이어 모델이 TCP +Z와 일치해야 합니다.")
    C = np.asarray(correction["C_base_m"], dtype=float)
    if (C.shape != (4, 4) or not np.isfinite(C).all() or not np.allclose(C[3], [0, 0, 0, 1])
            or not np.allclose(C[:3, :3].T @ C[:3, :3], np.eye(3), rtol=0, atol=1e-9)
            or not np.isclose(np.linalg.det(C[:3, :3]), 1.0)):
        raise ValueError("터치 보정 변환이 유효하지 않습니다.")
    world_from_optical = fixed_transform(ET.parse(robot).getroot(), "World", base) @ C
    optical_from_world = np.linalg.inv(world_from_optical)
    estimate = estimated_pass(estimate, measured, request, run)
    if len(estimate["passes"]) != 1:
        raise ValueError("홍익 H형강 접근에는 단일 기준 용접선이 필요합니다.")
    direction = dict(estimate["passes"][0].get("weld_direction") or {})
    root_corner = None
    if post:
        poses = {end: optical_from_world @ tcp(report["states"][name]) for end, name in NODES.items()}
        span = poses["goal"][:3, 3] - poses["start"][:3, 3]
        along = span @ np.asarray(estimate["seam_frame"]["u"])
        direction.update(travel="S->E" if along >= 0 else "E->S", sign_t=1 if along >= 0 else -1)
        mode = "P1 후 재스캔의 P2 보정점"
    else:
        programme = read_source(request["source_programme"])
        if programme["arrival"]["pass_role"] != "root" or programme["arrival"]["wire_mm"] != length_mm:
            raise ValueError("스캔의 루트 목표와 현재 와이어 모델이 일치하지 않습니다.")
        saved = load_pass_posture_poses(position, f"hbeam_p{number}")
        target_source = saved["source"]
        angles = {end: (optical_from_world @ tcp(saved["states"][name]))[:3, :3] for end, name in NODES.items()}
        ends = estimate["passes"][0]
        aims = {}
        for end in NODES:
            M = np.asarray(ends[f"{end}_tcp_pose_base_mm"], dtype=float)
            aims[end] = (M[:3, 3] + programme["arrival"]["nozzle_to_point_mm"] * M[:3, 2]) / 1000
        mode = "두 끝점 보정과 P1 교시 각도의 루트점"
        if number == 2:
            root = load_pass_posture_poses(position, "hbeam_p1")
            seam_axis = world_from_optical[:3, :3] @ np.asarray(estimate["seam_frame"]["u"])
            offsets, reverse = pass_offsets(root["states"], saved["states"], wire, seam_axis)
            if reverse:
                aims["start"], aims["goal"] = aims["goal"], aims["start"]
                first, last = direction["travel"].split("->")
                direction.update(sign_t=-direction["sign_t"], travel=f"{last}->{first}")
            aims = {end: aim + optical_from_world[:3, :3] @ offsets[end] for end, aim in aims.items()}
            mode = "P1 기준선과 저장된 P2 와이어 상대 위치"
        poses = {}
        for end in NODES:
            pose = np.eye(4)
            pose[:3, :3] = angles[end]
            pose[:3, 3] = aims[end] - angles[end] @ wire
            poses[end] = pose
        if joint == "top_flange" and number == 1:
            from construct_robot.application.hbeam_p1_root import corner_targets

            waits = {end: np.linalg.solve(tcp(saved["states"][state]), tcp(saved["states"][WAIT_NODES[end]]))
                     for end, state in NODES.items()}
            corners = corner_targets(result_path, measured, angles, direction, wire, waits=waits)
            poses = {end: entry["poses"][0][0] for end, entry in corners.items()}
            root_corner = corners[node]
            mode = "실측 베벨 루트 모서리에서 와이어가 두 면에 닿는 위치"
    if not all(np.isfinite(pose).all() for pose in poses.values()):
        raise ValueError("패스 접근 목표에 유효하지 않은 좌표가 있습니다.")
    tip = (poses[node] @ np.r_[wire, 1.0])[:3]
    arrival = dict(pass_index=number, source=source_record(target_source), target_rule=mode,
                   nozzle_to_point_mm=length_mm, wire_touches_the_point=root_corner is not None)
    return dict(result=result_source, run=run, joint=joint, est=estimate, node=node,
                correction_source=correction_source,
                platform_config=result["platform_config"]["path"], frame=base, tcp_frame=request["tcp_frame"],
                T_tcp=poses[node], poses=poses, arrival=arrival, wire_mm=length_mm, root_corner=root_corner,
                programme=request["source_programme"],
                design_point_m=root_corner["point"] if root_corner is not None else tip, wire_end_m=tip,
                weld_direction=direction), correction_path
