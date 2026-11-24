"""Reference scan, two wire touches and a fresh two-scan workflow for flat specimens."""

import copy
import hashlib
import os
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import yaml

from construct_robot.application import scan_correction, scan_four_pass
from construct_robot.application.direct_scan import load_scan_pose
from construct_robot.application.pass_postures import load_pass_posture_poses, posture_file, posture_name
from construct_robot.application.scan_cycle_params import passes_for
from construct_robot.core.scan_reference import SeamFrame, aim_from_tcp, matrix_quat, quat_matrix
from construct_robot.io.teaching_yaml import atomic_yaml, save_initial_state_yaml

ENDS = ("start", "goal")
ESTIMATE_FILES = ("estimate.json", "kiro/pass_1.yaml", "kiro/pass_1_info.yaml")
GROUP = "right_manipulator"
# World nominal plate normals from the 2026-11-06 1G and 2026-11-13 3G KIRO recordings.
# The candidate TCP rotations are in (P1 travel, transverse, plate normal) coordinates.
SCAN_VIEWS = {
    "1G": {"normal": (-.01717945, .00854546, .99981590),
           "orientation": (-.11514579, .99322043, -.00869796, .01337808), "standoff_mm": 370},
    "3G": {"normal": (.03522343, .99862897, .03872334),
           "orientation": (-.13089280, .98508243, -.10792338, .02884830), "standoff_mm": 380},
}


def work_dir(position):
    passes_for(position)
    return Path(os.environ.get("CONSTRUCT_PLATE_WELD_ROOT",
                               Path.home() / "scan_data" / "plate_weld")).expanduser() / position.lower()


def new_work_dir(root, prefix):
    root.mkdir(parents=True, exist_ok=True)
    return Path(mkdtemp(prefix=prefix, dir=root))


def read_yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def file_record(path):
    path = Path(path).expanduser().resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def check_record(record):
    path = Path(record["path"])
    if file_record(path) != record:
        raise ValueError(f"기록한 파일이 변경되었습니다 · {path}")
    return path


def scan_record(folder):
    folder = Path(folder).resolve()
    return {"folder": str(folder), "files": [file_record(folder / "hongik_estimate" / name) for name in ESTIMATE_FILES]}


def verify_scan(record):
    for item in record["files"]:
        check_record(item)
    return Path(record["folder"])


def wire_vector(root_pass):
    wire = np.asarray(root_pass["L_m"], float)
    if wire.ndim == 0:
        wire = np.array([0.0, 0.0, float(wire)])
    if wire.shape != (3,) or not np.isfinite(wire).all() or np.linalg.norm(wire) <= 0.0:
        raise ValueError("유효한 TCP→와이어 끝 보정값이 필요합니다.")
    return wire


def _root(detail):
    return next(row for row in detail["passes"] if row["k"] == 1)


def taught_postures(position, passes):
    postures = {k: load_pass_posture_poses(position, posture_name(position, k)) for k in passes}
    for k, posture in postures.items():
        if not {"weld_start", "weld_end"} <= posture["states"].keys():
            raise ValueError(f"{position} P{k} 용접 시작·끝 자세를 교시하세요.")
    return postures


def _orientations(postures, position):
    return {k: {"source": str(posture["source"]), "captured_for": [k], "weld_position": position,
                "joints": (posture["states"]["weld_start"]["names"], posture["states"]["weld_start"]["positions"])}
            for k, posture in postures.items()}


def create_reference(folder, scan_dir, paths, calib, position, weld_direction):
    postures = taught_postures(position, (1,))
    pose = scan_four_pass.four_pass_targets(scan_dir, None, _orientations(postures, position), position=position,
                                            passes=(1,), plate_postures=postures)[1]
    detail = scan_correction.load_estimate_detail(scan_dir)
    wire = wire_vector(_root(detail))
    reference = {
        "position": position,
        "weld_direction": weld_direction,
        "scan": scan_record(scan_dir),
        "route": [file_record(path) for path in paths],
        "p1_posture": file_record(postures[1]["source"]),
        "calibration": file_record(calib),
        "wire_tcp_m": wire.tolist(),
        "root_wire_world_m": {end: aim_from_tcp(*pose[end], wire).tolist() for end in ENDS},
    }
    path = folder / "reference.yaml"
    atomic_yaml(path, reference)
    return path


def validate_reference(path, calib, position):
    reference = read_yaml(path)
    if reference.get("position") != position:
        raise ValueError(f"{position} 평판 기준 스캔이 필요합니다.")
    check_record(reference["calibration"])
    if file_record(calib) != reference["calibration"]:
        raise ValueError("센서 보정 파일이 달라졌습니다. 기준 스캔을 다시 수행하세요.")
    current_posture = posture_file(position, posture_name(position, 1))
    if current_posture is None or file_record(current_posture) != reference["p1_posture"]:
        raise ValueError("P1 교시 자세가 달라졌습니다. 기준 스캔과 터치를 다시 수행하세요.")
    verify_scan(reference["scan"])
    for row in reference["route"]:
        check_record(row)
    detail = scan_correction.load_estimate_detail(reference["scan"]["folder"])
    current_wire = wire_vector(_root(detail))
    if not np.allclose(current_wire, reference["wire_tcp_m"], atol=1e-9, rtol=0):
        raise ValueError("와이어 끝 보정값이 달라졌습니다. 기준 스캔과 터치를 다시 수행하세요.")
    return reference, detail


def record_touch(reference_path, end, measured_pose):
    """Save the wire-tip contact measured from the current right-arm TCP pose."""
    if end not in ENDS:
        raise ValueError(f"unknown plate end {end!r}")
    reference = read_yaml(reference_path)
    xyz, quat = tcp_arrays(measured_pose)
    tip = aim_from_tcp(xyz, quat, reference["wire_tcp_m"])
    target = reference_path.with_name(f"touch_{end}.yaml")
    atomic_yaml(target, {"reference": file_record(reference_path), "end": end, "tcp_world_m": xyz.tolist(),
                         "tcp_quat_xyzw": quat.tolist(), "wire_world_m": tip.tolist()})
    return tip


def touch_offsets(reference_path, reference, detail):
    frame = detail["frame"]
    offsets, points = {}, {}
    for end in ENDS:
        record = read_yaml(reference_path.with_name(f"touch_{end}.yaml"))
        if record.get("reference") != file_record(reference_path) or record.get("end") != end:
            raise ValueError("현재 기준 스캔의 P1 시작·끝 접촉 기록이 필요합니다.")
        point = np.asarray(record["wire_world_m"], float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError(f"{end} 접촉 위치가 유효하지 않습니다.")
        points[end] = point
        offsets[end] = frame.to_local(point - reference["root_wire_world_m"][end]).tolist()
    direction = np.subtract(reference["root_wire_world_m"]["goal"], reference["root_wire_world_m"]["start"])
    if float((points["goal"] - points["start"]) @ direction) <= 0.0:
        raise ValueError("P1 시작과 끝의 터치 순서를 확인하세요.")
    return offsets


def touch_records(reference_path):
    return [file_record(reference_path.with_name(f"touch_{end}.yaml")) for end in ENDS]


def registration(reference, measured):
    """Rigid alignment of the two measured seam frames (centred between the same ends)."""
    source, target = reference["frame"], measured["frame"]
    scan_four_pass.check_seam_turn({"seam_frame": {"u": source.u, "n": source.n}}, {"u": target.u, "n": target.n})
    if float(source.u @ target.u) <= 0.0 or reference["bevel_sign_w"] != measured["bevel_sign_w"]:
        raise ValueError("기준과 새 스캔의 이음매 방향 또는 베벨 면이 다릅니다.")
    old_basis, new_basis = (np.column_stack((f.u, f.w, f.n)) for f in (source, target))
    rot = new_basis @ old_basis.T
    centres = [np.mean([_root(d)[f"aim_{end}"] for end in ENDS], axis=0) for d in (reference, measured)]
    return rot, centres[1] - rot @ centres[0]


def tcp_arrays(pose):
    return (np.array([getattr(pose.position, axis) for axis in "xyz"]),
            np.array([getattr(pose.orientation, axis) for axis in "xyzw"]))


def recommended_scan_pose(position, tcp):
    """Orient the scanner at the current TCP using the taught P1 seam directions."""
    view = SCAN_VIEWS[position]
    root = taught_postures(position, (1,))[1]["states"]
    axis = np.subtract(root["weld_end"]["position_m"], root["weld_start"]["position_m"])
    frame = SeamFrame.from_estimate(axis, view["normal"])
    axes = np.column_stack((frame.u, frame.w, frame.n))
    quat = matrix_quat(axes @ quat_matrix(view["orientation"]))
    target = copy.deepcopy(tcp)
    for key, value in zip("xyzw", quat):
        setattr(target.orientation, key, float(value))
    return target


def aligned_route(paths, folder, rotation, translation):
    """Transform C/D with the seam; keep the taught joints as seeds for checked IK."""
    output = []
    for index, path in enumerate(paths):
        taught = load_scan_pose(path)
        tcp = copy.deepcopy(taught.tcp)
        xyz, quat = tcp_arrays(tcp)
        for axis, val in zip("xyz", rotation @ xyz + translation):
            setattr(tcp.position, axis, float(val))
        for axis, val in zip("xyzw", matrix_quat(rotation @ quat_matrix(quat))):
            setattr(tcp.orientation, axis, float(val))
        output.append(folder / f"aligned_{index}.yaml")
        save_initial_state_yaml(output[-1], GROUP, taught.joint_names, taught.positions, tcp,
                                {"source": str(path), "kind": "plate_scan_ik_seed"})
    return output


def retarget_postures(postures, wire, rotation):
    """Carry the taught wire offsets between passes at the same seam station."""
    labels = dict(zip(ENDS, ("weld_start", "weld_end")))
    root = postures[1]["states"]
    if not all("position_m" in root[name] for name in labels.values()):
        raise ValueError("P1의 시작·끝 TCP 교시 좌표가 필요합니다.")
    def tip(state):
        return aim_from_tcp(state["position_m"], state["orientation_xyzw"], wire)

    p, q = (tip(root[name]) for name in labels.values())
    axis = q - p
    length = float(np.linalg.norm(axis))
    if length < 0.005:
        raise ValueError("P1의 교시 시작점과 끝점이 너무 가깝습니다.")
    axis /= length
    for k, posture in postures.items():
        states = posture["states"]
        if k != 1:
            offsets = {end: tip(states[name]) - p for end, name in labels.items()}
            if (offsets["goal"] - offsets["start"]) @ axis < 0:
                offsets["start"], offsets["goal"] = offsets["goal"], offsets["start"]
            posture["tip_offsets_world_m"] = {
                end: rotation @ (offset - axis * float(offset @ axis)) for end, offset in offsets.items()
            }
        for state in states.values():
            state["orientation_xyzw"] = matrix_quat(rotation @ quat_matrix(state["orientation_xyzw"]))


def run_production(run, reference_path, calib, position, conditions, capture, *, check_cancel, fitted_touches=None):
    """Acquire both pre-weld scans, then use the correction scan's frame for the saved touch offsets."""
    reference, detail = validate_reference(reference_path, calib, position)
    touches = touch_records(reference_path)
    if fitted_touches is not None and touches != fitted_touches:
        raise ValueError("터치 기록이 달라졌습니다. 기준 터치 보정을 다시 계산하세요.")
    offsets = touch_offsets(reference_path, reference, detail)
    paths = [check_record(row) for row in reference["route"]]
    passes = passes_for(position)
    postures = taught_postures(position, passes)
    check_cancel()
    first = capture("initial", paths, False)
    measured = scan_correction.load_estimate_detail(first)
    rotation, shift = registration(detail, measured)
    aligned = aligned_route(paths, run, rotation, shift)
    check_cancel()
    check_record(reference["calibration"])
    corrected = capture("correction", aligned, True)
    corrected_detail = scan_correction.load_estimate_detail(corrected)
    registration(measured, corrected_detail)
    torch_rotation, _ = registration(detail, corrected_detail)
    retarget_postures(postures, reference["wire_tcp_m"], torch_rotation)
    check_cancel()
    validate_reference(reference_path, calib, position)
    if touch_records(reference_path) != touches:
        raise ValueError("스캔 중 터치 기록이 변경되었습니다.")
    folder, targets = scan_four_pass.write_four_pass_teaching(
        corrected, None, orientations=_orientations(postures, position), position=position, passes=passes, out_dir=run / "passes",
        archive=False, plate_offsets=offsets, plate_postures=postures,
    )
    check_cancel()
    path = run / "result.yaml"
    atomic_yaml(path, {
        "position": position, "reference": file_record(reference_path),
        "touches": touches,
        "initial": scan_record(first), "correction": scan_record(corrected), "pass_folder": str(folder),
        "scan_route": [file_record(path) for path in aligned],
        "completed_pass": 0,
        "route_alignment": {"rotation": rotation.tolist(), "translation_m": shift.tolist()},
        "passes": {k: {"recipe": conditions[k], "file": file_record(folder / f"pass_{k}.yaml"),
                       "review": targets[k].get("target_review_required", [])} for k in passes},
    })
    return path


def run_rescan(run, previous_path, calib, position, completed_pass, capture, *, check_cancel):
    """Update only the remaining passes with the actual post-weld measurement."""
    previous = read_yaml(previous_path)
    all_passes = passes_for(position)
    last = previous.get("completed_pass", 0)
    if previous["position"] != position or not max(1, last) <= completed_pass <= last + 1:
        raise ValueError("직전 결과에서 다음 용접 완료 패스를 순서대로 선택하세요.")
    remaining = tuple(k for k in all_passes if k > completed_pass)
    if not remaining:
        raise ValueError("재스캔할 다음 패스가 없습니다.")
    reference_path = check_record(previous["reference"])
    reference, detail = validate_reference(reference_path, calib, position)
    for touch in previous["touches"]:
        check_record(touch)
    offsets = touch_offsets(reference_path, reference, detail)
    prior_scan = verify_scan(previous.get("rescan") or previous["correction"])
    paths = [check_record(row) for row in previous["scan_route"]]
    postures = taught_postures(position, (1, *remaining))
    check_cancel()
    scan = capture(f"after_p{completed_pass}", paths, True)
    measured = scan_correction.load_estimate_detail(scan)
    rotation, _ = registration(detail, measured)
    delta, shift = registration(scan_correction.load_estimate_detail(prior_scan), measured)
    aligned = aligned_route(paths, run, delta, shift)
    retarget_postures(postures, reference["wire_tcp_m"], rotation)
    check_cancel()
    validate_reference(reference_path, calib, position)
    for touch in previous["touches"]:
        check_record(touch)
    folder, targets = scan_four_pass.write_four_pass_teaching(
        scan, None, orientations=_orientations(postures, position), position=position, passes=remaining,
        out_dir=run / "passes", archive=False, plate_offsets=offsets, plate_postures=postures,
        plate_after_pass=completed_pass,
    )
    check_cancel()
    passes = dict(previous["passes"])
    for k in remaining:
        passes[k] = {**passes[k], "file": file_record(folder / f"pass_{k}.yaml"),
                     "review": targets[k].get("target_review_required", [])}
    path = run / "result.yaml"
    atomic_yaml(path, {**previous, "passes": passes, "completed_pass": completed_pass, "rescan": scan_record(scan),
                       "scan_route": [file_record(waypoint) for waypoint in aligned], "previous": file_record(previous_path)})
    return path
