"""Reference scan, two wire touches and a fresh two-scan workflow for flat specimens."""

import copy
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from tempfile import mkdtemp
from xml.etree import ElementTree

import numpy as np
import yaml

from construct_robot.application import scan_four_pass
from construct_robot.application.direct_scan import load_scan_pose
from construct_robot.application.pass_postures import load_pass_posture_poses, posture_name, read_pass_posture_poses
from construct_robot.application.plate_preview_geometry import plate_section_registration
from construct_robot.application.scan_cycle_params import passes_for
from construct_robot.application.scan_start_touch import (
    CENTRE_PROBE_CLEARANCE_M, START_TOUCH_SLOW_APPROACH_M_S,
)
from construct_robot.application.tcp_calibration import DEFAULT_WIRE_DIRECTION_TCP, stickout_mm, stickout_tip_tcp_m
from construct_robot.core.cartesian_path_common import named_tcp_linear_waypoints, quaternion_angular_distance
from construct_robot.core.hbeam_placement import fixed_transform
from construct_robot.core.scan_calib import calib_matrix
from construct_robot.core.scan_reference import (
    PlateTouchTransform, SeamFrame, aim_from_tcp, map_torch_orientation, matrix_quat, quat_matrix, seam_rotation,
    world_bevel_axis,
)
from construct_robot.io.scan_calib import load_calib_pose
from construct_robot.io.teaching_yaml import (
    atomic_yaml,
    parse_teaching_snapshot_entry,
    read_pass_teaching_reference,
    save_initial_state_yaml,
    teaching_config_dir,
)

ENDS = ("start", "goal")
END_LABELS = {"start": "시작", "goal": "끝"}
LANDMARK_LABELS = {"square_top": "수직벽 윗모서리", "bevel_top": "베벨 윗모서리"}
FOUR_CORNERS = tuple((landmark, end) for landmark in LANDMARK_LABELS for end in ENDS)
SQUARE_CORNERS = tuple(("square_top", end) for end in ENDS)
FOUR_CORNER_METHOD = "four_upper_corners"
SQUARE_CORNER_METHOD = "two_square_upper_corners"
UPPER_CORNER_METHODS = {FOUR_CORNER_METHOD: FOUR_CORNERS, SQUARE_CORNER_METHOD: SQUARE_CORNERS}
PASS_CORNER_METHOD = "per_pass_square_upper_corners"
TOUCH_BASES = ("EOAT", "플랜지")
FLANGE_LINK = "right_manipulator_link_ee"
DESIGN_REGISTRATION_FRAME = "square_wall_design"
PLATE_ROOT_FILL_APPROACH_SPEED_M_S = .002
ESTIMATE_FILES = ("estimate.json", "kiro/pass_1.yaml", "kiro/pass_1_info.yaml")
GROUP = "right_manipulator"
# Bevel placement in the existing 1G and 3G Welding teaching sets. This describes the source poses.
TAUGHT_BEVEL_WORLD = {"1G": "-X", "3G": "+X"}
_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def scan_view(position):
    path = teaching_config_dir() / "plate_scan_views.yaml"
    doc = read_yaml(path)
    if doc.get("schema") != "construct_robot.plate_scan_views/2" or position not in doc.get("views", {}):
        raise ValueError(f"{position} 가상 평판 스캔 자세가 없습니다 · {path}")
    return doc["views"][position]


def work_dir(position):
    passes_for(position)
    return Path(os.environ.get("CONSTRUCT_PLATE_WELD_ROOT",
                               Path.home() / "scan_data" / "plate_weld")).expanduser() / position.lower()


def new_work_dir(root, prefix):
    root.mkdir(parents=True, exist_ok=True)
    return Path(mkdtemp(prefix=prefix, dir=root))


def retain_initial_inference(scan, recordings):
    """Publish the small first-stage inference at a stable path for pairing and replay."""
    from tempfile import TemporaryDirectory

    scan, recordings = Path(scan), Path(recordings)
    recordings.mkdir(parents=True, exist_ok=True)
    destination = recordings / scan.name
    with TemporaryDirectory(prefix=".inference-", dir=recordings) as staging:
        pending = Path(staging) / scan.name
        shutil.copytree(scan / "hongik_estimate", pending / "hongik_estimate")
        meta = json.loads((scan / "scan.json").read_text())
        meta.update(raw_retained=False, files={})
        (pending / "scan.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        pending.rename(destination)
    return destination


def read_yaml(path):
    return yaml.load(path.read_text(encoding="utf-8"), Loader=_YAML_LOADER) or {}


def file_record(path):
    path = Path(path).expanduser().resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def check_record(record):
    path = Path(record["path"])
    if file_record(path) != record:
        raise ValueError(f"기록한 파일이 변경되었습니다 · {path}")
    return path


def scan_record(folder):
    from construct_robot.application.kiro_estimate import INITIAL_END_FEATURES

    folder = Path(folder).resolve()
    paths = [folder / "hongik_estimate" / name for name in ESTIMATE_FILES]
    evidence = folder / "hongik_estimate" / INITIAL_END_FEATURES
    if evidence.is_file():
        paths.append(evidence)
    return {"folder": str(folder), "files": [file_record(path) for path in paths]}


def verify_scan(record):
    for item in record["files"]:
        check_record(item)
    return Path(record["folder"])


def touch_wire():
    """Flat-plate wire tip in right TCP coordinates, in metres: the Connection tab stick-out on the torch axis
    (operator 2026-11-29: the plate follows the Connection tab wire, 18 mm; it was the fixed URDF 18 mm)."""
    return stickout_tip_tcp_m()


def taught_postures(position, passes, *, pass_records=None):
    postures = {}
    for k in passes:
        saved = (pass_records or {}).get(k, {}).get("posture")
        posture = (read_pass_posture_poses(check_record(saved)) if saved else
                   load_pass_posture_poses(position, posture_name(position, k)))
        if not {"weld_start", "weld_end"} <= posture["states"].keys():
            raise ValueError(f"{position} P{k} 용접 시작·끝 자세를 교시하세요.")
        postures[k] = posture
    return postures


def _orientations(postures, position):
    return {k: {"source": str(posture["source"]), "captured_for": [k], "weld_position": position,
                "joints": (posture["states"]["weld_start"]["names"], posture["states"]["weld_start"]["positions"])}
            for k, posture in postures.items()}


def create_reference(folder, scan_dir, paths, calib, position, weld_direction, *, bevel_direction=None, initial_scan=None,
                     completed_pass=None, route_alignment=None):
    geometry = load_scan_geometry(scan_dir)
    reference = {
        "position": position,
        "weld_direction": weld_direction,
        "scan": scan_record(scan_dir),
        "route": [file_record(path) for path in paths],
        "calibration": file_record(calib),
    }
    if length := geometry.get("specimen", {}).get("weld_length_mm"):
        reference["weld_length_mm"] = length
    if initial_scan is not None:
        reference["initial"] = scan_record(initial_scan)
    if completed_pass:
        reference["completed_pass"] = completed_pass
        reference["route_alignment"] = route_alignment
    if bevel_direction is not None:
        from construct_robot.application.kiro_estimate import measured_opening_landmarks

        reference["opening_landmarks_world_m"] = measured_opening_landmarks(scan_dir, bevel_direction)
        reference["bevel_direction_world"] = bevel_direction
        opening_corners(reference, square_only=True)
        reference["touch_mode"] = PASS_CORNER_METHOD
    path = folder / "reference.yaml"
    atomic_yaml(path, reference)
    return path


def reference_from_recent_scan(folder, result_path, calib, position, bevel_direction):
    result = read_yaml(result_path)
    if result.get("position") != position:
        raise ValueError(f"최근 {position} 평판 스캔이 필요합니다.")
    source, _ = validate_reference(check_record(result["reference"]), calib, position)
    rescan = result.get("rescan")
    scan = verify_scan(rescan or result["correction"])
    route = [check_record(record) for record in result["scan_route"]]
    initial = result.get("rescan_initial" if rescan else "initial")
    return create_reference(folder, scan, route, calib, position, source["weld_direction"],
                            bevel_direction=bevel_direction, initial_scan=verify_scan(initial) if initial else None,
                            completed_pass=result.get("completed_pass") if rescan and initial else None,
                            route_alignment=result.get("rescan_route_alignment"))


def validate_reference(path, calib, position):
    reference = read_yaml(path)
    if reference.get("position") != position:
        raise ValueError(f"{position} 평판 기준 스캔이 필요합니다.")
    check_record(reference["calibration"])
    if file_record(calib) != reference["calibration"]:
        raise ValueError("센서 보정 파일이 달라졌습니다. 기준 스캔을 다시 수행하세요.")
    verify_scan(reference["scan"])
    for row in reference["route"]:
        check_record(row)
    return reference, load_scan_geometry(reference["scan"]["folder"])


def reference_for_touch(path, calib, position, bevel_direction, *, latest_result=None):
    """Bind new contacts to the correction scan from the last prepared run, if any."""
    reference, _ = validate_reference(path, calib, position)
    if reference.get("bevel_direction_world") != bevel_direction:
        raise ValueError("기준 스캔과 같은 베벨 방향에서 랜드마크 터치를 기록하세요.")
    if latest_result is None:
        return path
    result = read_yaml(latest_result)
    if result["reference"] != file_record(path):
        raise ValueError("최근 스캔과 현재 기준의 연결을 확인하세요.")
    if (result.get("rescan") or result["correction"]) == reference["scan"]:
        return path
    folder = new_work_dir(work_dir(position), "reference_")
    return reference_from_recent_scan(folder, latest_result, calib, position, bevel_direction)


def load_scan_geometry(scan_dir, *, estimate_sha256=None, register_start=False):
    """Load the measured seam endpoints and frame from the sensor estimate."""
    source = Path(scan_dir).expanduser() / "hongik_estimate" / "estimate.json"
    raw = source.read_bytes()
    if estimate_sha256 is not None and hashlib.sha256(raw).hexdigest() != estimate_sha256:
        raise ValueError(f"패스 생성에 사용한 스캔 추정 파일이 변경되었습니다 · {source}")
    data = json.loads(raw)
    if register_start:
        from construct_robot.application.kiro_estimate import start_registered_plate_estimate
        data = start_registered_plate_estimate(data)
    groove = data.get("groove") or {}
    points = np.asarray([data["ends"][end]["point_m"] for end in ("S", "E")], float)
    if points.shape != (2, 3) or not np.isfinite(points).all() or np.linalg.norm(points[1] - points[0]) < .005:
        raise ValueError("레이저로 검출한 홈의 양 끝 좌표를 확인하세요.")
    return {"frame": SeamFrame.from_estimate(data["u"], data["n_plate"]), "ends": points,
            "top_normal_world": groove.get("plate_top_normal_world", data["n_plate"]),
            "weld_direction": data.get("weld_direction"),
            "bevel_sign_w": int(data.get("bevel_sign_w") or 1),
            "square_ends": [(data.get("corner2") or {}).get(end) for end in ("S", "E")],
            "specimen": data.get("specimen") or {},
            "material_length_m": groove["material_length_mm"] * .001 if "material_length_mm" in groove else None,
            "root_gap_mm": (data.get("groove") or {}).get("root_gap_mm"),
            "groove_depth_mm": (data.get("groove") or {}).get("depth_mm") or
            (data.get("specimen") or {}).get("thickness_mm")}


def opening_corners(reference, *, square_only=False):
    """Opening lips, ordered in the reference's welding START/GOAL direction."""
    keys = SQUARE_CORNERS if square_only else FOUR_CORNERS
    landmarks = reference.get("opening_landmarks_world_m") or {}
    corners = np.asarray([(landmarks.get(landmark) or {}).get(end, [np.nan] * 3)
                          for landmark, end in keys], float)
    if corners.shape != (len(keys), 3) or not np.isfinite(corners).all():
        feature = "수직벽" if square_only else "수직벽과 베벨"
        raise ValueError(f"{feature} 윗모서리의 양끝이 측정된 기준 스캔을 저장하세요.")
    return corners


def touch_path(reference_path, end, landmark=None, *, four_corners=False):
    if end not in ENDS or ((landmark is not None or four_corners) and landmark not in LANDMARK_LABELS):
        raise ValueError("평판 랜드마크 또는 시작·끝 선택을 확인하세요.")
    prefix = "touch_four_" if four_corners else "touch_"
    return reference_path.with_name(f"{prefix}{landmark + '_' if landmark else ''}{end}.yaml")


def record_touch(reference_path, end, measured_pose, *, landmark=None, four_corners=False):
    """Save the wire-tip contact measured from the current right-arm TCP pose."""
    target = touch_path(reference_path, end, landmark, four_corners=four_corners)
    if four_corners:
        opening_corners(read_yaml(reference_path))
    elif landmark is not None and landmark not in read_yaml(reference_path).get("opening_landmarks_world_m", {}):
        raise ValueError("윗모서리가 측정된 기준 스캔을 먼저 저장하세요.")
    xyz, quat = tcp_arrays(measured_pose)
    wire = touch_wire()
    tip = aim_from_tcp(xyz, quat, wire)
    record = {"reference": file_record(reference_path), "end": end, "tcp_world_m": xyz.tolist(),
              "tcp_quat_xyzw": quat.tolist(), "wire_world_m": tip.tolist(), "wire_tcp_m": wire.tolist()}
    if landmark is not None:
        record["landmark"] = landmark
    atomic_yaml(target, record)
    return tip


def _matching_touch(record, reference_record, landmark, end):
    return (isinstance(record, dict) and record.get("reference") == reference_record and record.get("end") == end
            and record.get("landmark") == landmark)


def _wire_contact(record, reference, wire):
    xyz = np.asarray(record.get("tcp_world_m"), float)
    quat = np.asarray(record.get("tcp_quat_xyzw"), float)
    if xyz.shape == (3,) and quat.shape == (4,) and np.isfinite(quat).all() and np.linalg.norm(quat) > 0.0:
        point = aim_from_tcp(xyz, quat, wire)
    else:
        recorded_wire = np.asarray(record.get("wire_tcp_m", reference.get("wire_tcp_m")), float)
        if recorded_wire.shape != wire.shape or not np.allclose(recorded_wire, wire, atol=1e-9, rtol=0):
            raise ValueError("18 mm 기준으로 다시 계산할 TCP 기록이 없습니다. 해당 점을 다시 터치하세요.")
        point = np.asarray(record.get("wire_world_m"), float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("접촉 위치가 유효하지 않습니다.")
    return point


def touch_offsets(reference_path, reference, detail, *, root_posture=None, landmark=None):
    frame = detail["frame"]
    wire = touch_wire()
    aims = (reference.get("root_wire_world_m") if landmark is None else
            reference.get("opening_landmarks_world_m", {}).get(landmark))
    if aims is None:
        if landmark is not None:
            raise ValueError("윗모서리가 측정된 기준 스캔을 먼저 저장하세요.")
        position = reference["position"]
        postures = taught_postures(position, (1,)) if root_posture is None else {1: root_posture}
        targets = scan_four_pass.four_pass_targets(
            reference["scan"]["folder"], None, _orientations(postures, position),
            position=position, passes=(1,), plate_postures=postures, wire_tcp_m=wire,
        )[1]
        aims = {end: aim_from_tcp(*targets[end], wire) for end in ENDS}
    offsets, points = {}, {}
    reference_record = file_record(reference_path)
    for end in ENDS:
        record = read_yaml(touch_path(reference_path, end, landmark))
        if not _matching_touch(record, reference_record, landmark, end):
            raise ValueError("현재 기준 스캔과 선택한 기준점의 시작·끝 터치 기록이 필요합니다.")
        point = _wire_contact(record, reference, wire)
        points[end] = point
        offsets[end] = frame.to_local(point - aims[end]).tolist()
    direction = np.subtract(aims["goal"], aims["start"])
    if float((points["goal"] - points["start"]) @ direction) <= 0.0:
        raise ValueError("시작과 끝의 터치 순서를 확인하세요.")
    return offsets


def touch_records(reference_path, landmark=None, *, four_corners=False):
    keys = FOUR_CORNERS if four_corners else tuple((landmark, end) for end in ENDS)
    return [file_record(touch_path(reference_path, end, feature, four_corners=four_corners)) for feature, end in keys]


def recorded_four_corners(reference_path):
    reference_record = file_record(reference_path)
    recorded = []
    for landmark, end in FOUR_CORNERS:
        path = touch_path(reference_path, end, landmark, four_corners=True)
        if path.is_file() and _matching_touch(read_yaml(path), reference_record, landmark, end):
            recorded.append((landmark, end))
    return tuple(recorded)


def check_touch_wire(reference_path, touches, *, fit_wire=None):
    current = touch_wire()
    error = (f"터치 보정이 현재 Connection 탭 와이어 {stickout_mm():g} mm와 다릅니다. "
             "Connection 탭 와이어를 기록 당시 길이로 맞추거나, 현재 길이로 터치를 다시 기록하세요.")

    def matches(values):
        vector = np.asarray(values, float)
        return vector.shape == current.shape and np.allclose(vector, current, atol=1e-9, rtol=0.)

    if fit_wire is not None and not matches(fit_wire):
        raise ValueError(error)
    for item in touches:
        record = read_yaml(check_record(item))
        recorded = record.get("wire_tcp_m")
        if recorded is None:
            recorded = read_yaml(reference_path).get("wire_tcp_m")
        if not matches(recorded):
            raise ValueError(error)


def reference_fit_record(touches, offsets, *, landmark=None):
    result = {"touches": touches, "offsets_seam_m": offsets, "wire_tcp_m": touch_wire().tolist()}
    if landmark is not None:
        result["landmark"] = landmark
    return result


def pass_touch_path(reference_path, number, end):
    if number not in (1, 2, 3, 4) or end not in ENDS:
        raise ValueError("평판 패스와 시작·끝을 확인하세요.")
    return reference_path.with_name(f"touch_p{number}_square_top_{end}.yaml")


def record_pass_touch(reference_path, number, end, tcp_pose, flange_pose, posture):
    """Store both frame poses evaluated from the same standstill joint sample."""
    target = pass_touch_path(reference_path, number, end)
    opening_corners(read_yaml(reference_path), square_only=True)
    xyz, quat = tcp_arrays(tcp_pose)
    flange_xyz, flange_quat = tcp_arrays(flange_pose)
    wire = touch_wire()
    tip = aim_from_tcp(xyz, quat, wire)
    if not np.isfinite(tip).all() or not np.isfinite(flange_xyz).all():
        raise ValueError("접촉 위치가 유효하지 않습니다.")
    inv_flange = quat_matrix(flange_quat).T
    # Express the active URDF's nominal 18 mm wire in the mechanical flange frame.
    flange_tip = inv_flange @ (tip - flange_xyz)
    flange_axis = inv_flange @ quat_matrix(quat) @ np.asarray(DEFAULT_WIRE_DIRECTION_TCP)
    atomic_yaml(target, {
        "reference": file_record(reference_path), "pass": number, "end": end, "landmark": "square_top",
        "posture": posture, "tcp_world_m": xyz.tolist(), "tcp_quat_xyzw": quat.tolist(),
        "wire_world_m": tip.tolist(), "wire_tcp_m": wire.tolist(),
        "flange_link": FLANGE_LINK, "flange_world_m": flange_xyz.tolist(),
        "flange_quat_xyzw": flange_quat.tolist(), "wire_flange_m": flange_tip.tolist(),
        "wire_axis_flange": flange_axis.tolist(), "wire_flange_source": "urdf_nominal_18mm",
    })
    return tip


def recorded_pass_ends(reference_path, number):
    reference_record = file_record(reference_path)
    return tuple(end for end in ENDS if (path := pass_touch_path(reference_path, number, end)).is_file()
                 and _matching_touch(row := read_yaml(path), reference_record, "square_top", end)
                 and row.get("pass") == number)


def pass_fit_set(basis, fits):
    if basis not in TOUCH_BASES:
        raise ValueError("평판 보정 기준을 선택하세요.")
    return {"method": PASS_CORNER_METHOD, "basis": basis, "passes": fits}


def is_pass_corner_fit(fit):
    return (fit or {}).get("method") == PASS_CORNER_METHOD


def _pass_contacts(rows, reference, number, basis):
    if basis == "EOAT":
        return [_wire_contact(row, reference, touch_wire()) for row in rows]
    points = np.asarray([row["wire_flange_m"] for row in rows], float)
    axes = np.asarray([row["wire_axis_flange"] for row in rows], float)
    if (any(row.get("flange_link") != FLANGE_LINK for row in rows)
            or points.shape != (2, 3) or axes.shape != (2, 3)
            or not np.isfinite(points).all() or not np.allclose(points[0], points[1], atol=1e-7, rtol=0.)
            or not np.allclose(np.linalg.norm(axes, axis=1), 1.)
            or not np.allclose(axes[0], axes[1], atol=1e-7, rtol=0.)):
        raise ValueError(f"P{number} 양끝의 플랜지 와이어 모델이 다릅니다. 양끝을 다시 기록하세요.")
    return [aim_from_tcp(row["flange_world_m"], row["flange_quat_xyzw"], tip)
            for row, tip in zip(rows, points, strict=True)]


def fit_pass_corners(reference_path, reference, detail, number, basis):
    if basis not in TOUCH_BASES or number not in passes_for(reference["position"]):
        raise ValueError("평판 보정 기준과 패스를 확인하세요.")
    if recorded_pass_ends(reference_path, number) != ENDS:
        raise ValueError(f"P{number} 자세로 수직면 윗모서리의 시작·끝을 기록하세요.")
    records = [file_record(pass_touch_path(reference_path, number, end)) for end in ENDS]
    check_touch_wire(reference_path, records)
    rows = [read_yaml(check_record(item)) for item in records]
    posture = file_record(taught_postures(reference["position"], (number,))[number]["source"])
    if any(row["posture"] != posture for row in rows):
        raise ValueError(f"P{number} 용접 자세가 바뀌었습니다. 윗모서리 양끝을 다시 기록하세요.")
    contacts = _pass_contacts(rows, reference, number, basis)
    return {"basis": basis, "pass": number, "posture": posture, "touches": records,
            "wire_tcp_m": touch_wire().tolist(),
            **_fit_opening_transform(opening_corners(reference, square_only=True), contacts, detail, SQUARE_CORNERS,
                                     anchor_start=reference["position"] == "1G")}


def fitted_pass_transform(reference_path, fit, position, number):
    row = fit["passes"].get(number) if is_pass_corner_fit(fit) else None
    if not row or row.get("pass") != number or row.get("basis") != fit.get("basis"):
        raise ValueError(f"P{number} 자세의 수직벽 2점 보정을 계산하세요.")
    paths = [pass_touch_path(reference_path, number, end) for end in ENDS]
    if recorded_pass_ends(reference_path, number) != ENDS or row["touches"] != list(map(file_record, paths)):
        raise ValueError(f"P{number} 터치 기록이 달라졌습니다. 보정을 다시 계산하세요.")
    if row["posture"] != file_record(taught_postures(position, (number,))[number]["source"]):
        raise ValueError(f"P{number} 용접 자세가 바뀌었습니다. 윗모서리 양끝을 다시 기록하세요.")
    check_touch_wire(reference_path, row["touches"], fit_wire=row.get("wire_tcp_m"))
    return PlateTouchTransform.from_record(row.get("transform_seam"))


def fit_upper_corners(reference_path, reference, detail, *, square_only=False):
    """Fit one rigid transform. With the square-wall ends, the scan supplies the roll about the seam."""
    method = SQUARE_CORNER_METHOD if square_only else FOUR_CORNER_METHOD
    landmarks = UPPER_CORNER_METHODS[method]
    source = opening_corners(reference, square_only=square_only)
    if not set(landmarks).issubset(recorded_four_corners(reference_path)):
        raise ValueError("현재 기준 스캔에서 수직벽 윗모서리의 양끝을 기록하세요." if square_only else
                         "현재 기준 스캔에서 수직벽과 베벨 윗모서리 네 꼭짓점을 기록하세요.")
    records = [file_record(touch_path(reference_path, end, landmark, four_corners=True)) for landmark, end in landmarks]
    reference_record = file_record(reference_path)
    wire = touch_wire()
    check_touch_wire(reference_path, records)
    contacts = []
    for (landmark, end), item in zip(landmarks, records, strict=True):
        record = read_yaml(check_record(item))
        if not _matching_touch(record, reference_record, landmark, end):
            raise ValueError("보정 중 기준 스캔 또는 터치 기록이 변경됐습니다.")
        contacts.append(_wire_contact(record, reference, wire))
    return {"method": method, "touches": records, "wire_tcp_m": wire.tolist(),
            **_fit_opening_transform(source, contacts, detail, landmarks)}


def _fit_opening_transform(corners, contacts, detail, landmarks, *, anchor_start=False):
    frame = detail["frame"]
    centre = np.mean(detail["ends"], axis=0)
    axes = np.column_stack((frame.u, frame.w, frame.n))
    source = (corners - centre) @ axes
    target = (np.asarray(contacts) - centre) @ axes
    if not np.isfinite(target).all():
        raise ValueError("접촉 위치가 유효하지 않습니다.")
    square_only = len(landmarks) == len(SQUARE_CORNERS)

    # Preserve the order of the ends and, with four contacts, the order across the opening.
    pairs = ((0, 1),) if square_only else ((0, 1), (2, 3), (0, 2), (1, 3))
    for a, b in pairs:
        if (source[b] - source[a]) @ (target[b] - target[a]) <= 0.:
            raise ValueError("수직벽 윗모서리의 시작·끝 기록을 확인하세요." if square_only else
                             "수직벽·베벨의 구분과 각 윗모서리의 시작·끝 기록을 확인하세요.")
    if square_only:
        # Orthogonalize the scan normal to each measured edge, keeping its full 3D direction.
        source_edge, touched_edge = (SeamFrame.from_estimate(points[1] - points[0], [0., 0., 1.])
                                     for points in (source, target))
        rotation = (np.column_stack((touched_edge.u, touched_edge.w, touched_edge.n))
                    @ np.column_stack((source_edge.u, source_edge.w, source_edge.n)).T)
    else:
        x, y = source - source.mean(axis=0), target - target.mean(axis=0)
        if any(np.linalg.matrix_rank(points) < 2 for points in (x, y)):
            raise ValueError("네 꼭짓점이 두 윗모서리를 이루는지 확인하세요.")
        u, _, vt = np.linalg.svd(x.T @ y)
        rotation = vt.T @ np.diag([1., 1., np.linalg.det(vt.T @ u.T)]) @ u.T
    if rotation[0, 0] <= 0. or rotation[2, 2] <= 0.:
        raise ValueError("보정된 이음 방향 또는 시편 앞면이 뒤집혔습니다. 터치한 점을 확인하세요.")
    origin, destination = (source[0], target[0]) if anchor_start else (source.mean(axis=0), target.mean(axis=0))
    transform = PlateTouchTransform(rotation, destination - rotation @ origin)
    residuals = np.linalg.norm(transform.apply(source) - target, axis=1) * 1000.
    return {"transform_seam": transform.record(),
            "residual_mm": {f"{landmark}_{end}": float(value)
                            for (landmark, end), value in zip(landmarks, residuals, strict=True)},
            "rms_mm": float(np.sqrt(np.mean(residuals ** 2))),
            "rotation_deg": float(np.rad2deg(np.arccos(np.clip((np.trace(rotation) - 1.) / 2., -1., 1.))))}


def fit_four_corners(reference_path, reference, detail):
    return fit_upper_corners(reference_path, reference, detail)


def is_upper_corner_fit(fit):
    return is_pass_corner_fit(fit) or (fit or {}).get("method") in UPPER_CORNER_METHODS


def validate_landmark_fit(reference, fit):
    if is_upper_corner_fit(fit):
        opening_corners(reference, square_only=fit["method"] != FOUR_CORNER_METHOD)
        return
    if reference.get("touch_mode") in (FOUR_CORNER_METHOD, PASS_CORNER_METHOD):
        raise ValueError("현재 기준 스캔에서 패스 자세별 수직벽 2점 보정을 계산하세요.")
    landmarks = reference.get("opening_landmarks_world_m")
    if landmarks and (fit or {}).get("landmark") not in landmarks:
        raise ValueError("선택한 윗모서리의 양끝을 기록하고 랜드마크 보정을 계산하세요.")


def fitted_upper_corner_transform(reference_path, fit):
    landmarks = UPPER_CORNER_METHODS.get((fit or {}).get("method"))
    if landmarks is None:
        raise ValueError("수직벽 2점 또는 4점 보정을 계산하세요.")
    paths = [touch_path(reference_path, end, feature, four_corners=True) for feature, end in landmarks]
    if not set(landmarks).issubset(recorded_four_corners(reference_path)) or fit["touches"] != list(map(file_record, paths)):
        raise ValueError("터치 기록이 달라졌습니다. 윗모서리 보정을 다시 계산하세요.")
    check_touch_wire(reference_path, fit["touches"], fit_wire=fit.get("wire_tcp_m"))
    return PlateTouchTransform.from_record(fit.get("transform_seam"))


def fitted_offsets(reference_path, fit):
    landmark = fit.get("landmark")
    if fit["touches"] != touch_records(reference_path, landmark):
        raise ValueError("터치 기록이 달라졌습니다. 저장한 기준 보정의 기록을 확인하세요.")
    check_touch_wire(reference_path, fit["touches"], fit_wire=fit.get("wire_tcp_m"))
    offsets = {}
    for end in ENDS:
        values = np.asarray(fit["offsets_seam_m"][end], float)
        if values.shape != (3,) or not np.isfinite(values).all():
            raise ValueError("저장된 기준 보정 좌표가 유효하지 않습니다.")
        offsets[end] = values.tolist()
    return offsets


def check_bevel_direction(geometry, direction):
    if direction is None:
        return
    bevel_world = geometry["bevel_sign_w"] * geometry["frame"].w
    if float(bevel_world @ world_bevel_axis(direction)) <= 0.0:
        raise ValueError(f"스캔에서 계산한 베벨이 선택한 World {direction}와 다릅니다. 해당 방향으로 다시 스캔하세요.")


def _world_touch_transform(transform, geometry, *, reference=None, start_fit=None):
    if reference is None:
        return transform.in_world(geometry["frame"], np.mean(geometry["ends"], axis=0))
    # Carry the calibrated reference with the same rigid placement used to align the scan view.
    baseline = transform.in_world(reference["frame"], np.mean(reference["ends"], axis=0))
    rotation, translation = registration(reference, geometry, allow_bevel_flip=True, use_design_section=True)
    rotated = rotation @ baseline.rotation @ rotation.T
    world = PlateTouchTransform(rotated, rotation @ baseline.translation + translation - rotated @ translation)
    if start_fit is not None:
        rows = [read_yaml(check_record(rec)) for rec in start_fit["touches"]]
        start, _ = _pass_contacts(rows, {}, start_fit["pass"], start_fit["basis"])
        section = plate_section_registration(geometry)
        travel = world.rotation @ section.scan_axes[:, 0]
        if anchors := section.datum_landmarks:
            # Carry the taught tip's offset from the observed lip in the specimen frame.
            placed_start = anchors["scan_start_m"] + rotation @ (start - anchors["reference_start_m"])
        else:
            # The cap can hide both lips. The registered section supplies the placement.
            placed_start = rotation @ start + translation
        offset = float((placed_start - world.apply(section.scan_start)) @ travel)
        world = PlateTouchTransform(world.rotation, world.translation + offset * travel)
    return world


def checked_pass_file(result, calib, position, number, *, bevel_direction=None):
    if result["position"] != position:
        raise ValueError(f"{position} 패스 생성 결과를 선택하세요.")
    row = result["passes"][number]
    if row.get("review"):
        raise ValueError(f"P{number} 관측을 확인하세요 · {', '.join(row['review'])}")
    reference_path = check_record(result["reference"])
    reference, reference_geometry = validate_reference(reference_path, calib, position)
    fit = result.get("reference_fit") or {}
    transform = None
    if not is_pass_corner_fit(fit):
        check_touch_wire(reference_path, result["touches"], fit_wire=fit.get("wire_tcp_m"))
    if reference.get("opening_landmarks_world_m"):
        validate_landmark_fit(reference, fit)
        if is_pass_corner_fit(fit):
            transform = fitted_pass_transform(reference_path, fit, position, number)
        elif is_upper_corner_fit(fit):
            transform = fitted_upper_corner_transform(reference_path, fit)
        else:
            fitted_offsets(reference_path, fit)
    if posture := row.get("posture") or reference.get("p1_posture"):
        anchor = number if row.get("posture") else 1
        current = taught_postures(position, (anchor,))[anchor]["source"]
        if file_record(current) != posture:
            raise ValueError(f"P{anchor} 용접 자세가 바뀌었습니다. 패스 계획을 다시 생성하세요.")
    path = check_record(row["file"])
    if bevel_direction is not None or transform is not None:
        geometry = pass_scan_geometry(path, corrected=False)
        check_bevel_direction(geometry, bevel_direction)
        if transform is not None:
            saved = geometry.pop("touch_transform")
            source = reference_geometry if result.get("registration_frame") == DESIGN_REGISTRATION_FRAME else None
            if geometry.get("top_section") is not None:
                source = _reference_top_geometry(reference, source)
            start_fit = fit["passes"][number] if "taught_length_m" in geometry else None
            expected = _world_touch_transform(transform, geometry, reference=source, start_fit=start_fit)
            if (saved is None or not np.allclose(saved.rotation, expected.rotation, atol=1e-8, rtol=0.)
                    or not np.allclose(saved.translation, expected.translation, atol=1e-8, rtol=0.)):
                raise ValueError(f"P{number} 파일과 현재 윗모서리 보정이 다릅니다. 패스를 다시 생성하세요.")
    return path


def pass_scan_geometry(path, *, corrected=True):
    provenance = read_yaml(path)["generated_from"]
    scan = Path(provenance["scan"])
    register_start = (provenance.get("plate_section") or {}).get("length_registration") == "weld_start"
    data = {"scan": scan, **load_scan_geometry(scan, estimate_sha256=provenance["estimate_sha256"],
                                              register_start=register_start)}
    section = provenance.get("plate_section") or {}
    if "top_section" in section:
        data["top_section"] = section["top_section"]
    if section.get("length_datum") == "taught_start":
        data["taught_length_m"] = float(section["design_length_mm"]) * .001
        data["datum_landmarks"] = section.get("datum_landmarks")
    saved = provenance.get("plate_touch_transform_world")
    transform = PlateTouchTransform.from_record(saved) if saved is not None else None
    data["touch_transform"] = transform
    if corrected:
        data["plate_section"] = plate_section_registration(data, provenance.get("plate_touch_offsets_seam_m"))
    if corrected and transform is not None:
        data["frame"] = transform.rotated_frame(data["frame"])
        data["ends"] = transform.apply(data["ends"])
        data["square_ends"] = [transform.apply(point) if point is not None else None for point in data["square_ends"]]
    return data


@dataclass(frozen=True)
class PlatePassPreview:
    scan: Path
    tcp_poses: tuple
    wire_tcp_m: np.ndarray
    geometry: dict
    offsets: dict | None

    @property
    def transform(self):
        return self.geometry.get("touch_transform")

    @property
    def wire_points(self):
        return np.asarray([aim_from_tcp(*pose, self.wire_tcp_m) for pose in self.tcp_poses])


def pass_preview(result, calib, position, number, *, bevel_direction):
    """The selected pass's scan and final TCP poses from the file used for motion."""
    path = checked_pass_file(result, calib, position, number, bevel_direction=bevel_direction)
    reference = read_pass_teaching_reference(path, number)
    if reference["target_review_required"]:
        raise ValueError(f"P{number} 관측을 확인한 뒤 패스를 다시 생성하세요.")
    geometry = pass_scan_geometry(path, corrected=False)
    offsets = read_yaml(path)["generated_from"].get("plate_touch_offsets_seam_m")
    return PlatePassPreview(geometry["scan"], tuple(tcp_arrays(reference[end]) for end in ENDS),
                            touch_wire(), geometry, offsets)


def _offset_tcp(pose, displacement):
    result = copy.deepcopy(pose)
    for axis, value in zip("xyz", displacement, strict=True):
        setattr(result.position, axis, getattr(result.position, axis) + float(value))
    return result


# A wall-fillet target (1G P2) this close to the square wall is entered on ONE straight line from a wait moved toward the
# bevel, and the start touch searches along that line: the wire is nearest the wall only at the target height (operator
# 2026-11-29: the P2 touch probe hit the wall above the target, entering 2.7 mm above it at 0.5 mm from the wall).
PLATE_WALL_LINE_APPROACH_M = 0.003
PLATE_WALL_APPROACH_BEVEL_BIAS_M = 0.001


@dataclass(frozen=True)
class PlateGrooveApproach:
    wait: object
    opening: tuple
    normal_entry: object
    probe_clearance_m: float
    search_up: np.ndarray | None = None       # the touch search direction (outward); None = the plate normal


FAILED_INITIAL_DIR = "failed_initial"
FAILED_INITIAL_KEEP = 3


def keep_failed_initial_scans(workspace, root, keep=FAILED_INITIAL_KEEP):
    """Copy the transient first scans of a failed pair (/dev/shm, deleted with the pair) to root/failed_initial for
    diagnosis (operator 2026-11-29: an after-P2 initial scan failed and could not be inspected); the newest `keep` stay.
    Returns the copy, or None when there was nothing to keep. Never raises (the scan's own error matters)."""
    try:
        scans = sorted(p for p in Path(workspace).iterdir() if p.is_dir()) if workspace else []
        if not scans:
            return None
        base = Path(root) / FAILED_INITIAL_DIR
        base.mkdir(parents=True, exist_ok=True)
        # the name starts with the copy time: name order = age order (directory mtimes can tie)
        target = Path(mkdtemp(prefix=f"{time.time_ns():020d}_{scans[-1].name}_", dir=base))
        for scan in scans:
            shutil.copytree(scan, target / scan.name)
        for old in sorted(p for p in base.iterdir() if p.is_dir())[:-keep]:
            shutil.rmtree(old, ignore_errors=True)
        return target
    except OSError:
        return None


def groove_approach(section, target, *, direct_from_wait=False, wall_fillet=False):
    """Locate the wait above the lip and the separate entry for a normal touch probe."""
    tip = aim_from_tcp(*tcp_arrays(target), touch_wire())
    travel = (section.corrected[1] - section.corrected[0]) / section.length
    basis = np.column_stack((travel, section.section_axes))
    station, across, height = np.linalg.solve(basis, tip - section.corrected[0])
    top = section.nominal_depth_m
    centre = section.nominal_opening_m / 2.
    below = top - height
    recessed = below > 1e-9
    wall_line = wall_fillet and recessed and float(across) < PLATE_WALL_LINE_APPROACH_M
    wait_across = centre + (PLATE_WALL_APPROACH_BEVEL_BIAS_M if wall_line else 0.)
    wait_height = max(top, float(height)) + scan_four_pass.WAIT_LIFT_M
    wait_tip, lip_tip = section.world([[station, wait_across, wait_height], [station, wait_across, top]])
    opening = (_offset_tcp(target, lip_tip - tip),) if recessed and not direct_from_wait and not wall_line else ()
    # A normal clearance is needed only for the explicitly configured Traverse probe.
    probe_clearance = min(CENTRE_PROBE_CLEARANCE_M, float(below) / 2.) if recessed else CENTRE_PROBE_CLEARANCE_M
    up = section.section_axes[:, 1]
    search_up = None
    if wall_line:
        line = np.asarray(wait_tip, float) - tip
        search_up = line / np.linalg.norm(line)
        # the same clearance above the target, measured along the plate normal, on the line
        up = search_up / float(search_up @ section.section_axes[:, 1])
    normal_entry = _offset_tcp(target, up * probe_clearance)
    return PlateGrooveApproach(_offset_tcp(target, wait_tip - tip), opening, normal_entry, probe_clearance, search_up)


def configure_plate_weld_approach(steps, section, position, number):
    """Use the same opening waypoints for a generated flat-plate weld and its endpoint check."""
    stages = {step.get("weld_scenario_stage"): step for step in steps}
    far, wait, contact = (stages[name] for name in ("weld_wait", "start_wait", "start_contact"))
    motion = stages["weld_motion"]
    policy = contact.get("start_touch_probe")
    start = contact["start_touch_nominal"] if policy else motion["points"][0]
    direct = number < passes_for(position)[-1]
    wall_fillet = position == "1G" and number == 2
    entry = groove_approach(section, start, direct_from_wait=direct, wall_fillet=wall_fillet)
    normal = section.section_axes[:, 1]
    far_pose = far["tcp_pose"]
    if float((tcp_arrays(far_pose)[0] - tcp_arrays(entry.wait)[0]) @ normal) <= 0.0:
        raise ValueError("평판 WELD WAIT와 홈 입구 사이의 이격을 확인하세요.")
    if quaternion_angular_distance(far_pose.orientation, start.orientation) > 1e-6:
        far_pose = copy.deepcopy(far_pose)
        far_pose.orientation = copy.deepcopy(start.orientation)
        far.update(tcp_pose=far_pose, resolve_target_tcp_ik=True)
    candidates = (entry.wait, *entry.opening)
    wait.update(type="motion", points=(far_pose, entry.wait), path_kind="plate_start_wait_over_opening",
                interpolation_step=.002, collision_checking=True, touch_guard=True, continue_after_touch=False,
                accept_initial_touch=False, plate_groove_entry=True)
    contact.update(plate_groove_entry=True, touch_guard=True, accept_initial_touch=False,
                   collision_checking=True, interpolation_step=.002)
    if policy:
        candidates = (*candidates, entry.normal_entry)
        up = normal if entry.search_up is None else entry.search_up
        # along a tilted line the clearance is the distance on that line to the normal-clearance entry
        clearance = entry.probe_clearance_m / float(up @ normal)
        policy = {**policy, "search_up_world": up.tolist(), "approach_clearance_m": clearance,
                  **({"wall_line_approach": True} if entry.search_up is not None else {})}
        bottom = _offset_tcp(start, -up * float(policy["max_descent_m"]))
        contact.update(start_touch_probe=policy, start_touch_via=entry.opening, points=(*candidates, bottom))
        if direct:
            contact["start_touch_approach_speed_m_s"] = PLATE_ROOT_FILL_APPROACH_SPEED_M_S
    else:
        contact.update(points=(*candidates, start), path_kind="plate_opening_to_weld_start",
                       tcp_speed_m_s=PLATE_ROOT_FILL_APPROACH_SPEED_M_S if direct else START_TOUCH_SLOW_APPROACH_M_S,
                       continue_after_touch=False)
        contact.pop("taught_wait_direct", None)

    exit_route = groove_approach(section, motion["points"][-1], direct_from_wait=direct, wall_fillet=wall_fillet)
    egress = (*exit_route.opening, exit_route.wait)
    stages["goal_wait"].update(type="motion", points=egress, path_kind="plate_weld_end_through_opening",
                               interpolation_step=.002, collision_checking=True, plate_groove_exit=True)
    steps[:] = [step for step in steps if step.get("weld_scenario_stage") != "start_safe"]
    # DO0 may have been switched off by a previous aborted attempt.
    enable_touch = {key: value for key, value in stages["touch_output_on"].items()
                    if key not in ("weld_scenario_id", "weld_scenario_stage")}
    enable_touch["parallel_slot"] = int(steps[0]["parallel_slot"])
    for step in steps:
        step["parallel_slot"] = int(step["parallel_slot"]) + 1
    steps.insert(0, enable_touch)
    return (far_pose, *candidates, *motion["points"], *egress)


def _wire_axis_clearance(pose, normal, height):
    """Withdraw along the wire axis until the requested normal clearance."""
    outward = -quat_matrix(tcp_arrays(pose)[1])[:, 2]
    outward_height = float(outward @ normal)
    if outward_height <= 0.0:
        raise ValueError("현재 토치의 와이어 축으로 시편 바깥쪽에 이격할 수 없습니다.")
    return outward * (height / outward_height)


def move_pass_endpoint(node, path, number, end, scale, scan_geometry, *, position, check_cancel, on_progress):
    """Enter via the selected pass's start or goal wait and approach the TCP with the touch guard."""
    label = f"P{number}"
    reference = read_pass_teaching_reference(path, number)
    if reference["target_review_required"]:
        raise ValueError(f"{label} 관측을 확인한 뒤 패스를 다시 생성하세요.")

    def clearance(which):
        name = {"start": "weld_wait", "goal": "weld_finish"}[which]
        group, names, positions, pose = parse_teaching_snapshot_entry(
            name, reference["additional_pose_entries"].get(name))
        if group != GROUP:
            raise ValueError(f"{name} 오른팔 대기 자세가 필요합니다.")
        return names, positions, pose

    target = reference[end]
    wait_name = {"start": "START WAIT", "goal": "GOAL WAIT"}[end]
    section = scan_geometry.get("plate_section")
    direct = section is not None and number < passes_for(position)[-1]
    entry = (groove_approach(section, target, direct_from_wait=direct, wall_fillet=position == "1G" and number == 2)
             if section is not None else None)
    endpoint_wait = entry.wait if entry is not None else copy.deepcopy(reference[f"{end}_wait"])
    seed_names, seed, wait = clearance(end)
    # Finish orienting the torch at clearance height before entering the groove.
    wait.orientation = copy.deepcopy(target.orientation)
    endpoint_wait.orientation = copy.deepcopy(target.orientation)
    target_xyz, target_quat = tcp_arrays(target)
    wire = touch_wire()
    target_wire = aim_from_tcp(target_xyz, target_quat, wire) * 1000.0
    on_progress("와이어 목표 World (" + ", ".join(f"{v:.2f}" for v in target_wire) + f") mm · {path}")
    frame = scan_geometry["frame"]
    normal = section.section_axes[:, 1] if section is not None else frame.n
    wait_delta = tcp_arrays(wait)[0] - target_xyz
    wait_height = float(wait_delta @ normal)
    if wait_height < 0.0:
        normal, wait_height = -normal, -wait_height
    depth = section.nominal_depth_m if section is not None else float(scan_geometry.get("groove_depth_mm") or 0.0) * 1e-3
    if not np.isfinite(depth) or not 0.0 < depth < wait_height - scan_four_pass.WAIT_LIFT_M:
        raise ValueError(f"{label} 접근에 필요한 홈 깊이와 대기 자세 간격을 확인할 수 없습니다.")
    entry_height = depth + scan_four_pass.WAIT_LIFT_M
    near_height = float((tcp_arrays(endpoint_wait)[0] - target_xyz) @ normal)
    if not 0.0 < near_height < wait_height:
        raise ValueError(f"{label} {wait_name}와 목표점 사이의 이격을 확인하세요.")
    names, joints, current, _ = node.capture_measured_teaching_snapshot(GROUP, "plate_pass_endpoint")
    xyz = tcp_arrays(current)[0]
    if (np.linalg.norm(xyz - target_xyz) <= .0001 and
            quaternion_angular_distance(current.orientation, target.orientation) <= np.radians(.1)):
        return "이미 목표 자세에 있습니다."

    def validate_touch_state(*, allow_contact=False):
        state = node.node_touch_input_states.get("right")
        if state is None:
            raise RuntimeError("Fastech DI0 접촉 신호를 확인할 수 없습니다.")
        if state and not allow_contact:
            raise RuntimeError("Fastech DI0에 접촉이 남아 있습니다. 토치를 시편에서 이격하세요.")

    def cartesian(points, label, **options):
        return dict(planning_group=GROUP, points=points, interpolation_step=.002, velocity_scale=scale,
                    path_kind=label, plate_joint_path=True, touch_guard=True, **options)

    def run(runner, step, execute):
        check_cancel()
        ok, message = runner(step, execute)
        if not ok:
            if execute and (step is approach or step is first) and "stopped by Fastech DI0" in message:
                edge = getattr(node, "touch_guard_edge_pose", None)
                if edge is not None:
                    error = aim_from_tcp(*tcp_arrays(edge), wire) - aim_from_tcp(target_xyz, target_quat, wire)
                    along, across, height = frame.to_local(error) * 1000.0
                    if direct:
                        phase = "개구부 위 대기 위치로 이동" if step is first else "개구부 위에서 직선 접근"
                        message += f" · {phase}"
                    elif entry is not None and entry.opening:
                        above_opening = (tcp_arrays(edge)[0] - tcp_arrays(entry.opening[0])[0]) @ normal
                        message += " · " + ("홈 입구 도달 전" if above_opening > 0.0 else "홈 입구 이후 사선 접근")
                    message += f" · 접촉 − 목표점 ({along:+.1f}, {across:+.1f}, {height:+.1f}) mm (길이, 횡방향, 높이)"
            raise RuntimeError(message)

    validate_touch_state(allow_contact=True)
    # Clear the opening before lifting or traversing to the other end.
    previous = min(ENDS, key=lambda key: np.linalg.norm(xyz - tcp_arrays(reference[key])[0]))
    previous_pose = reference[previous]
    origin = tcp_arrays(previous_pose)[0]
    from_root = xyz - origin
    current_height = float(from_root @ normal)
    retract_step = None
    previous_stroke = np.linalg.norm(_wire_axis_clearance(previous_pose, normal, entry_height))
    if current_height < entry_height and np.linalg.norm(from_root) <= previous_stroke + scan_four_pass.WAIT_LIFT_M:
        withdrawn = _offset_tcp(current, _wire_axis_clearance(current, normal, entry_height - current_height))
        previous_wait_height = float((tcp_arrays(clearance(previous)[2])[0] - origin) @ normal)
        points = named_tcp_linear_waypoints(current, withdrawn)
        if previous_wait_height > entry_height:
            lifted = _offset_tcp(withdrawn, normal * (previous_wait_height - entry_height))
            points += named_tcp_linear_waypoints(withdrawn, lifted)[1:]
        retract_step = cartesian(points, f"{label} 이격",
                                 allow_initial_touch_motion=True)
    else:
        validate_touch_state()

    seed_by_name = dict(zip(seed_names, seed, strict=True))
    move = dict(pose_name="plate_pass_clearance", pose_label=f"{label} 대기 자세", planning_group=GROUP,
                joint_names=names, positions=joints, tcp_pose=wait, velocity_scale=scale,
                use_joint_planning=True, plate_joint_path=True, touch_guard=True,
                plate_ik_seed=tuple(seed_by_name[name] for name in names))
    move["positions"] = node._closest_corrected_joint_target(move, wait)
    waypoints = named_tcp_linear_waypoints(wait, endpoint_wait)
    via = entry.opening if entry is not None else ()
    if not direct:
        for destination in (*via, target):
            waypoints.extend(named_tcp_linear_waypoints(waypoints[-1], destination)[1:])
    approach_options = dict(reuse_approved_plan=True, collision_checking=True, plate_groove_entry=entry is not None)
    first = cartesian(waypoints, f"{label} 개구부 위 대기 이동" if direct else f"{label} 목표점 접근",
                      tcp_speed_m_s=.005, start_joint_positions=move["positions"], **approach_options)
    approach = (cartesian(named_tcp_linear_waypoints(endpoint_wait, target), f"{label} 목표점 접근",
                          tcp_speed_m_s=PLATE_ROOT_FILL_APPROACH_SPEED_M_S, **approach_options)
                if direct else first)
    route = f"{wait_name}와 홈 입구 중앙" if via else wait_name
    on_progress(f"{route} 경유 접근 경로 계획 중")
    run(node.run_sequence_cartesian_motion, first, False)
    if retract_step is not None:
        on_progress("시편에서 이격 중")
        run(node.run_sequence_cartesian_motion, retract_step, True)
    validate_touch_state()
    on_progress("대기 자세로 이동 중")
    run(node.run_sequence_named_pose, move, True)
    on_progress("개구부 위 대기 위치로 이동 중" if direct else f"{route} 경유 목표 TCP 접근 중")
    run(node.run_sequence_cartesian_motion, first, True)
    if direct:
        validate_touch_state()
        on_progress("개구부 위 중앙에서 목표까지 저속 직선 접근 계획 중")
        run(node.run_sequence_cartesian_motion, approach, False)
        run(node.run_sequence_cartesian_motion, approach, True)
    return "도착"


def registration(reference, measured, *, allow_bevel_flip=False, use_design_section=False):
    """Rigid alignment of the two measured seam frames (centred between the same ends)."""
    source, target = reference["frame"], measured["frame"]
    if float(source.u @ target.u) <= 0.0 or (
            not allow_bevel_flip and reference["bevel_sign_w"] != measured["bevel_sign_w"]):
        raise ValueError("기준과 새 스캔의 이음매 방향 또는 베벨 면이 다릅니다.")
    if float(source.n @ target.n) <= 0.0:
        raise ValueError("기준과 새 스캔의 시편 앞면 방향이 다릅니다.")
    if use_design_section:
        sections = [plate_section_registration(data) for data in (reference, measured)]
        old_basis, new_basis = (section.axes for section in sections)
        at_start = measured.get("material_length_m") is not None
        centres = [section.world([[0. if at_start else section.length / 2., section.nominal_opening_m / 2.,
                                   section.nominal_depth_m]])[0] for section in sections]
    else:
        old_basis, new_basis = (np.column_stack((f.u, f.w, f.n)) for f in (source, target))
        centres = [data["ends"].mean(axis=0) for data in (reference, measured)]
    rot = new_basis @ old_basis.T
    return rot, centres[1] - rot @ centres[0]


def tcp_arrays(pose):
    return (np.array([getattr(pose.position, axis) for axis in "xyz"]),
            np.array([getattr(pose.orientation, axis) for axis in "xyzw"]))


def tcp_from_optical(calib, robot_description=None):
    """Use the v5 bracket dimensions and the selected laser-to-optical calibration."""
    if robot_description is None:
        model = teaching_config_dir().parent / "urdf_0528/construct_robot_0528_hongik_v5.urdf"
        robot_description = model.read_bytes()
    robot = ElementTree.fromstring(robot_description)
    link = "right_manipulator_link6"
    flange_to_tcp = fixed_transform(robot, link, "right_manipulator_ee_point")
    flange_to_laser = fixed_transform(robot, link, "hongik_laser_link")
    laser = load_calib_pose(calib)
    return np.linalg.solve(flange_to_tcp, flange_to_laser @ calib_matrix(laser["xyz"], laser["rpy"]))


def recommended_scan_poses(position, tcp, calib, robot_description=None, *, route=None):
    """Keep the simulated viewing angle at nearby positions anchored to the current tool."""
    view = scan_view(position)
    default_axis = np.asarray(view["nominal_axis_world"], float)
    normal = np.asarray(view["nominal_normal_world"], float)
    axis = default_axis
    if route is not None:
        start, end = (tcp_arrays(load_scan_pose(path).tcp)[0] for path in route)
        along = end - start
        along -= normal * (along @ normal) / (normal @ normal)
        if np.linalg.norm(along) >= .005:
            # Both directions describe the same seam. Keep the scan view on its calibrated side.
            axis = -along if along @ default_axis < 0.0 else along
    frame = SeamFrame.from_estimate(axis, normal)
    axes = np.column_stack((frame.u, frame.w, frame.n))
    optical_in_tcp = tcp_from_optical(calib, robot_description)
    rotation = axes @ quat_matrix(view["optical_orientation_xyzw"]) @ optical_in_tcp[:3, :3].T
    orientation = matrix_quat(rotation)
    xyz, current_orientation = tcp_arrays(tcp)

    target = copy.deepcopy(tcp)
    for axis, value in zip("xyzw", orientation):
        setattr(target.orientation, axis, float(value))
    yield target

    # Pivot about the scanner origin, then try nearby stations along the nominal scan direction.
    # No physical seam XYZ or C/D point is inferred here.
    optical_arm = optical_in_tcp[:3, 3]
    pivot_tcp = xyz + (quat_matrix(current_orientation) - rotation) @ optical_arm
    for along_m in (0., .08, -.08, .16, -.16):
        target = copy.deepcopy(target)
        for axis, value in zip("xyz", pivot_tcp + along_m * axes[:, 0]):
            setattr(target.position, axis, float(value))
        yield target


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


def reference_route_alignment(paths, scan, measured, calib):
    """Centre the first taught view on the measured seam while keeping its incidence and standoff."""
    from construct_robot.application.kiro_estimate import to_groove_centre

    (start, quat), (end, _) = (tcp_arrays(load_scan_pose(path).tcp) for path in paths)
    frame = measured["frame"]
    taught_axis = end - start
    source = SeamFrame.from_estimate(taught_axis, frame.n)
    sign = 1. if source.u @ frame.u >= 0. else -1.
    rotation = np.column_stack((sign * frame.u, sign * frame.w, frame.n)) @ np.column_stack(
        (source.u, source.w, source.n)).T

    middle = (start + end) / 2.
    optical = tcp_from_optical(calib)
    tool_rotation = rotation @ quat_matrix(quat)
    optical_origin = middle + tool_rotation @ optical[:3, 3]
    ray = tool_rotation @ optical[:3, 2]
    seam = measured["ends"].mean(axis=0)
    centre = to_groove_centre(scan, seam)
    centre = seam if centre is None else centre
    incidence = float(ray @ frame.n)
    if incidence >= -1e-6:
        raise ValueError("교시 스캔의 광축이 시편을 향하는지 확인하세요.")
    distance = float((centre - optical_origin) @ frame.n) / incidence
    if distance <= 0.:
        raise ValueError("교시 스캔과 시편 면의 위치를 확인하세요.")
    hit = optical_origin + ray * distance
    return rotation, middle - rotation @ middle + centre - hit


@dataclass(frozen=True)
class PlateScanPair:
    initial: Path
    correction: Path
    geometry: dict
    route: list[Path]
    alignment: dict


def save_initial_end_features(first_raw, initial, correction):
    """Retain only the first inference's P2/P4 measurements at the correction's wire stations."""
    from construct_robot.application import kiro_estimate as ke
    from construct_robot.application.scan_correction import load_estimate_detail, pass_target_tcp

    stage = ke.flat_plate_metadata(initial).get("purpose")
    number = {"plate_after_p1_initial": 2, "plate_after_p3_initial": 4}.get(stage)
    if number is None:
        return
    source = ke.plate_evidence_source(initial)
    raw_est = json.loads((Path(correction) / ke.ESTIMATE_DIR / "estimate.json").read_text())
    if raw_est["groove"].get("post_weld_reference_scan") != source["scan"]:
        raise ValueError("1차 스캔과 보정 스캔의 연결을 확인하세요.")
    first = ke.start_registered_plate_estimate(json.loads((Path(initial) / ke.ESTIMATE_DIR / "estimate.json").read_text()))
    points = ke.estimate_points(first_raw)
    ends = {end: [] for end in ENDS}
    detail = load_estimate_detail(correction, wire_tcp_m=touch_wire())
    # The longitudinal station is independent of the torch rotation and touch transform.
    quat = np.array([1., 0., 0., 0.])
    native = ke.start_registered_plate_estimate(raw_est)
    layouts = [(native, detail)]
    for register_start in (False, True):
        section = plate_section_registration(load_scan_geometry(correction, register_start=register_start))
        estimate = ke.registered_plate_estimate(correction, section)
        layouts.append((estimate, scan_four_pass.registered_design_detail(detail, estimate)))
    for estimate, layout in layouts:
        for end in ENDS:
            _, aim = pass_target_tcp(correction, number, end, quat, relative="design_layout", detail=layout)
            if number == 2:
                aim, _ = ke.plate_square_wall_aim(correction, end, aim, quat, estimate=estimate)
            else:
                aim, _ = ke.cap_aim_3g(correction, end, aim, np.empty((0, 3)), estimate=estimate)
            # Both station rules: from the observed overlap, and from the design end (1G design-length passes).
            for from_design in (False, True):
                if from_design:
                    aim = scan_four_pass.design_end_station_aim(estimate, end, aim)
                inset = ke.plate_feature_inset(estimate, end, number, aim, from_design)
                stations = ke.plate_design_end_insets(inset) if from_design else [inset]
                section_points = (ke._near_end(first, points, end, stations[0], stations[-1]) if from_design
                                  else points)
                for station in stations:
                    if any(abs(row["inset_m"] - station) < 1e-9 and bool(row.get("from_design_end")) == from_design
                           for row in ends[end]):
                        continue
                    found = ke._plate_end_measurement(first, section_points, end, number, station, from_design)
                    measurement = [found[0].tolist(), found[1]] if found is not None else None
                    ends[end].append({"inset_m": float(station), "measurement": measurement,
                                      **({"from_design_end": True} if from_design else {})})
    atomic_yaml(Path(correction) / ke.ESTIMATE_DIR / ke.INITIAL_END_FEATURES,
                {"pass": number, "initial": source, "correction": ke.plate_evidence_source(correction), "ends": ends})


def capture_plate_pair(folder, paths, capture, *, stages, align, check_cancel, calibration,
                       bevel_direction, resolve_initial_ik=False, correction_paths=None):
    """Measure the specimen frame, adapt C/D, then measure again on that route."""
    check_cancel()
    first = Path(capture(stages[0], paths, resolve_initial_ik))
    check_cancel()
    measured = load_scan_geometry(first)
    check_bevel_direction(measured, bevel_direction)
    rotation, shift = align(first, measured)
    route = aligned_route(paths if correction_paths is None else correction_paths, folder, rotation, shift)
    check_cancel()
    if calibration is not None:
        check_record(calibration)
    correction = Path(capture(stages[1], route, True))
    retained_initial = correction / "initial_inference" / first.name
    if retained_initial.is_dir():
        first = retained_initial
    geometry = load_scan_geometry(correction)
    check_bevel_direction(geometry, bevel_direction)
    registration(measured, geometry)
    check_cancel()
    return PlateScanPair(first, correction, geometry, route,
                         {"rotation": rotation.tolist(), "translation_m": shift.tolist()})


def run_reference(folder, paths, calib, position, weld_direction, capture, *, check_cancel, bevel_direction,
                  completed_pass=None):
    from construct_robot.application.kiro_estimate import uphill_direction

    calibration = file_record(calib)
    stage = f"after_p{completed_pass}" if completed_pass is not None else "reference"
    pair = capture_plate_pair(
        folder, paths, capture, stages=(f"{stage}_initial", f"{stage}_correction"), check_cancel=check_cancel,
        calibration=calibration, bevel_direction=bevel_direction,
        align=lambda scan, measured: reference_route_alignment(paths, scan, measured, calib),
    )
    if position == "3G":
        weld_direction = uphill_direction(pair.correction)
        if weld_direction != uphill_direction(pair.initial):
            raise ValueError("1차 스캔과 보정 스캔의 용접 방향이 다릅니다.")
    check_record(calibration)
    return create_reference(folder, pair.correction, pair.route, calib, position, weld_direction,
                            bevel_direction=bevel_direction, initial_scan=pair.initial,
                            completed_pass=completed_pass, route_alignment=pair.alignment)


def retarget_orientations(position, postures, geometry, *, weld_direction="S->E", offsets=None, plate_section=None):
    """Transfer each taught torch attitude from its own seam into the current workpiece."""
    measured = geometry["frame"]
    travel_sign = -1 if (geometry.get("weld_direction") or weld_direction) == "E->S" else 1
    delta = travel_sign * (geometry["ends"][1] - geometry["ends"][0])
    if offsets is not None:
        delta = delta + measured.to_world(np.subtract(offsets["goal"], offsets["start"]))
    target = SeamFrame.from_estimate(delta, measured.n)
    target_bevel = target.w * travel_sign * geometry["bevel_sign_w"]
    measured_axes = np.column_stack((target.u, target_bevel, target.n))
    wire = touch_wire()
    for number, posture in postures.items():
        target_axes = plate_section.scan_axes if plate_section is not None else measured_axes
        tips = []
        for name in ("weld_start", "weld_end"):
            state = posture["states"][name]
            tips.append(aim_from_tcp(state["position_m"], state["orientation_xyzw"], wire))
        taught = SeamFrame.from_estimate(tips[1] - tips[0], scan_four_pass.LIFT_AXIS[position])
        bevel_world = world_bevel_axis(posture.get("bevel_direction_world", TAUGHT_BEVEL_WORLD[position]))
        sign = 1 if taught.w @ bevel_world >= 0.0 else -1
        taught_axes = np.column_stack((taught.u, sign * taught.w, taught.n))
        mapping = target_axes @ taught_axes.T
        target_travel, _, target_normal = target_axes.T
        same_side_and_travel = np.linalg.det(mapping) > 0.0 and float(target_travel @ taught.u) > 0.0
        if not same_side_and_travel:
            roll, _ = seam_rotation({"u": taught.u, "n": taught.n}, {"u": target_travel, "n": target_normal})
            mapping = mapping @ roll.T
        for state in posture["states"].values():
            quat = state["orientation_xyzw"]
            if not same_side_and_travel:
                quat = matrix_quat(roll @ quat_matrix(quat))
            state["orientation_xyzw"] = map_torch_orientation(quat, mapping, keep_roll=not same_side_and_travel)
        posture["orientation_frames"] = {"taught_travel_bevel_normal": taught_axes.T.tolist(),
                                         "workpiece_travel_bevel_normal": target_axes.T.tolist()}


def _pass_landmark_transforms(reference_path, fit, position, passes):
    transforms = {k: fitted_pass_transform(reference_path, fit, position, k) for k in passes if k in fit["passes"]}
    if passes and not transforms:
        raise ValueError(f"P{passes[0]}부터 필요한 패스의 수직벽 2점 보정을 계산하세요.")
    return transforms


def _length_datum_landmarks(reference, scan):
    """Use the same visible upper edge in both scans, in welding order."""
    from construct_robot.application.kiro_estimate import measured_opening_landmarks
    from construct_robot.core.groove_estimate import GrooveEstimateError

    original = reference["opening_landmarks_world_m"]
    if Path(scan) == Path(reference["scan"]["folder"]):
        current = original
    else:
        estimate = json.loads((Path(scan) / "hongik_estimate" / "estimate.json").read_text())
        groove = estimate["groove"]
        observed = groove.get("opening_landmarks_world_m")
        key = estimate["weld_direction"].split("->")[0]
        sources = groove.get("landmark_sources") or {}
        current = {name: {"start": vertices[key]} for name, vertices in (observed or {}).items()
                   if key in vertices and (not sources or sources.get(name) == "exposed_face")}
        if observed is None and not groove.get("post_weld_feature") and (Path(scan) / "scan.npz").is_file():
            try:
                current = measured_opening_landmarks(scan, reference["bevel_direction_world"])
            except GrooveEstimateError:
                # An obscured lip cannot supply a second independent START observation.
                current = {}
    for name in ("square_top", "bevel_top"):
        if name in original and name in current:
            return {"feature": name, "reference_start_m": original[name]["start"],
                    "scan_start_m": current[name]["start"]}
    return None


def _reference_top_geometry(reference, baseline):
    lip = reference["opening_landmarks_world_m"]["square_top"]
    return dict(baseline, top_section={"square_top_m": [lip[end] for end in ENDS],
                                       "normal_world": baseline["top_normal_world"]})


def _pass_registration(reference, baseline, scan, measured, fit, fitted, *, pre_weld=False):
    """Return the per-pass wire corrections and their shared design section."""
    if fitted is None:
        return None, plate_section_registration(measured)
    taught_start = reference["position"] == "1G"
    if taught_start:
        length = reference.get("weld_length_mm", baseline["specimen"].get("weld_length_mm"))
        if length is None:
            raise ValueError("기준스캔의 시편 설계 길이를 확인하세요.")
        measured = dict(measured, taught_length_m=float(length) * .001)
        if pre_weld:
            from construct_robot.application.kiro_estimate import measured_plate_top_section

            baseline = _reference_top_geometry(reference, baseline)
            top = measured_plate_top_section(scan, reference["bevel_direction_world"])
            if Path(scan) == Path(reference["scan"]["folder"]):
                # Teaching was recorded against these exact upper-edge observations.
                top = dict(top, square_top_m=baseline["top_section"]["square_top_m"])
            measured.update(top_section=top, datum_landmarks={
                "feature": "square_top", "reference_start_m": baseline["top_section"]["square_top_m"][0],
                "scan_start_m": top["square_top_m"][0]})
        else:
            measured["datum_landmarks"] = _length_datum_landmarks(reference, scan)
    transforms = {k: _world_touch_transform(value, measured, reference=baseline,
                                            start_fit=fit["passes"][k] if taught_start else None)
                  for k, value in fitted.items()}
    return transforms, plate_section_registration(measured)


def _saved_reference_pair(reference, detail, bevel_direction):
    if not reference.get("initial") or reference.get("bevel_direction_world") != bevel_direction:
        raise ValueError("선택한 베벨 방향과 일치하는 1차·보정 기준 스캔이 필요합니다.")
    scan = verify_scan(reference["scan"])
    if reference.get("position") == "1G":
        detail = load_scan_geometry(scan, register_start=True)
    return PlateScanPair(verify_scan(reference["initial"]), scan, detail,
                         [check_record(row) for row in reference["route"]], reference.get("route_alignment") or {})


def _saved_result_pair(result, reference_record, completed, bevel_direction):
    if (result.get("reference") != reference_record or result.get("completed_pass", 0) != completed
            or result.get("bevel_direction_world") != bevel_direction):
        raise ValueError("현재 기준, 베벨 방향 및 용접 완료 패스가 일치하는 스캔을 선택하세요.")
    initial_key, correction_key = ("rescan_initial", "rescan") if completed else ("initial", "correction")
    if not result.get(initial_key) or not result.get(correction_key):
        raise ValueError("저장된 1차·보정 스캔을 확인하세요.")
    scan = verify_scan(result[correction_key])
    alignment_key = "rescan_route_alignment" if completed else "route_alignment"
    geometry = load_scan_geometry(scan, register_start=result.get("position") == "1G")
    return PlateScanPair(verify_scan(result[initial_key]), scan, geometry,
                         [check_record(row) for row in result["scan_route"]], result.get(alignment_key) or {})


def run_production(run, reference_path, calib, position, conditions, capture, *, check_cancel, fitted_touches=None,
                   reference_fit=None, bevel_direction=None, saved_result=None):
    """Acquire both pre-weld scans and carry the saved touch correction into the measured frame."""
    reference, detail = validate_reference(reference_path, calib, position)
    reference_record = file_record(reference_path)
    validate_landmark_fit(reference, reference_fit)
    landmark = (reference_fit or {}).get("landmark")
    upper_corners = is_upper_corner_fit(reference_fit)
    per_pass = is_pass_corner_fit(reference_fit)
    if per_pass and reference.get("completed_pass"):
        raise ValueError("용접 완료 패스 이후의 보정 스캔을 사용하세요.")
    passes = passes_for(position)
    if per_pass:
        fitted_passes = _pass_landmark_transforms(reference_path, reference_fit, position, passes)
        passes = tuple(fitted_passes)
        touches = [touch for k in passes for touch in reference_fit["passes"][k]["touches"]]
    else:
        fitted_passes = None
        touches = reference_fit["touches"] if upper_corners else touch_records(reference_path, landmark)
    fitted = fitted_upper_corner_transform(reference_path, reference_fit) if upper_corners and not per_pass else None
    if fitted_touches is not None and touches != fitted_touches:
        raise ValueError("터치 기록이 달라졌습니다. 기준 터치 보정을 다시 계산하세요.")
    offsets = fitted_offsets(reference_path, reference_fit) if reference_fit is not None and not upper_corners else None
    if reference_fit is None:
        check_touch_wire(reference_path, touches)
    postures = taught_postures(position, passes)
    if capture is None:
        pair = (_saved_result_pair(read_yaml(saved_result), reference_record, 0, bevel_direction)
                if saved_result is not None else _saved_reference_pair(reference, detail, bevel_direction))
    else:
        paths = [check_record(row) for row in reference["route"]]
        pair = capture_plate_pair(
            run, paths, capture, stages=("initial", "correction"), check_cancel=check_cancel,
            calibration=reference["calibration"], bevel_direction=bevel_direction,
            align=lambda _, measured: registration(
                detail, measured, allow_bevel_flip=bevel_direction is not None, use_design_section=upper_corners),
        )
    corrected, corrected_detail = pair.correction, pair.geometry
    registration(detail, corrected_detail, allow_bevel_flip=bevel_direction is not None)
    check_cancel()
    validate_reference(reference_path, calib, position)
    check_record(reference_record)
    if per_pass:
        _pass_landmark_transforms(reference_path, reference_fit, position, passes)
    elif upper_corners:
        fitted_upper_corner_transform(reference_path, reference_fit)
    elif touch_records(reference_path, landmark) != touches:
        raise ValueError("스캔 중 터치 기록이 변경되었습니다.")
    if offsets is None and not upper_corners:
        offsets = touch_offsets(reference_path, reference, detail)
    transform = _world_touch_transform(fitted, corrected_detail, reference=detail) if fitted is not None else None
    transforms, plate_section = (_pass_registration(reference, detail, corrected, corrected_detail, reference_fit,
                                                     fitted_passes, pre_weld=True) if upper_corners else (None, None))
    retarget_orientations(position, postures, corrected_detail, offsets=offsets,
                          weld_direction=reference.get("weld_direction", "S->E"), plate_section=plate_section)
    folder, targets = scan_four_pass.write_four_pass_teaching(
        corrected, None, orientations=_orientations(postures, position), position=position, passes=passes, out_dir=run / "passes",
        archive=False, plate_offsets=offsets, plate_transform=transform, plate_postures=postures, wire_tcp_m=touch_wire(),
        plate_section=plate_section, plate_transforms=transforms,
    )
    check_cancel()
    path = run / "result.yaml"
    atomic_yaml(path, {
        "position": position, "reference": reference_record, "bevel_direction_world": bevel_direction,
        "touches": touches, "reference_fit": (reference_fit if upper_corners else
                                              reference_fit_record(touches, offsets, landmark=landmark)),
        "initial": scan_record(pair.initial), "correction": scan_record(corrected), "pass_folder": str(folder),
        "scan_route": [file_record(path) for path in pair.route],
        "completed_pass": 0,
        "registration_frame": DESIGN_REGISTRATION_FRAME if upper_corners else None,
        "route_alignment": pair.alignment,
        "passes": {k: {"recipe": conditions[k], "file": file_record(folder / f"pass_{k}.yaml"),
                       "posture": file_record(postures[k]["source"]),
                       "review": targets[k].get("target_review_required", [])} for k in passes},
    })
    return path


def resume_scan_seed(reference, reference_path, position, previous):
    """Use a related estimate to start the scan, regardless of its pass history."""
    if (previous.get("position") == position and previous.get("reference") == file_record(reference_path)
            and previous.get("scan_route")):
        return previous.get("rescan") or previous["correction"], previous["scan_route"]
    return reference["scan"], reference["route"]


def has_rescan_history(previous, reference_path, position, completed_pass, remaining):
    last = previous.get("completed_pass", 0)
    return (previous.get("position") == position and previous.get("reference") == file_record(reference_path)
            and max(1, last) <= completed_pass <= last + 1
            and all("recipe" in previous.get("passes", {}).get(k, {}) for k in remaining))


def run_rescan(run, previous_path, calib, position, completed_pass, capture, *, check_cancel,
               reference_path=None, conditions=None, reference_fit=None, bevel_direction=None):
    """Regenerate remaining targets from a new scan pair or a saved post-weld reference."""
    previous = read_yaml(previous_path) if previous_path is not None else {}
    all_passes = passes_for(position)
    resume = reference_path is not None
    if not resume:
        last = previous.get("completed_pass", 0)
        if previous["position"] != position or not max(1, last) <= completed_pass <= last + 1:
            raise ValueError("직전 결과에서 다음 용접 완료 패스를 순서대로 선택하세요.")
        reference_path = check_record(previous["reference"])
    remaining = tuple(k for k in all_passes if k > completed_pass)
    if completed_pass not in all_passes:
        raise ValueError("재스캔할 용접 완료 패스를 확인하세요.")
    reference, detail = validate_reference(reference_path, calib, position)
    reference_record = file_record(reference_path)
    if reference_fit is None and previous.get("reference") == reference_record:
        reference_fit = previous.get("reference_fit")
    validate_landmark_fit(reference, reference_fit)
    landmark = (reference_fit or {}).get("landmark")
    upper_corners = is_upper_corner_fit(reference_fit)
    per_pass = is_pass_corner_fit(reference_fit)
    fitted = fitted_upper_corner_transform(reference_path, reference_fit) if upper_corners and not per_pass else None
    base_offsets = fitted_offsets(reference_path, reference_fit) if reference_fit is not None and not upper_corners else None
    touches = [] if resume else previous["touches"]
    fitted_passes = None
    if per_pass:
        fitted_passes = _pass_landmark_transforms(reference_path, reference_fit, position, remaining)
        remaining = tuple(fitted_passes)
        touches = [touch for k in remaining for touch in reference_fit["passes"][k]["touches"]]
    elif reference_fit is not None:
        touches = reference_fit["touches"]
    else:
        check_touch_wire(reference_path, touches)
    manual = resume or previous.get("manual_resume", False)
    records = None if resume else previous["passes"]
    postures = taught_postures(position, remaining, pass_records=None if per_pass else records) if remaining else {}
    if capture is None:
        if not resume or not upper_corners:
            raise ValueError("완료 패스와 베벨 방향이 일치하는 1차·보정 스캔 및 윗모서리 보정이 필요합니다.")
        if previous_path is not None:
            pair = _saved_result_pair(previous, reference_record, completed_pass, bevel_direction)
        elif reference.get("completed_pass") == completed_pass:
            pair = _saved_reference_pair(reference, detail, bevel_direction)
        else:
            raise ValueError("완료 패스와 베벨 방향이 일치하는 1차·보정 스캔이 필요합니다.")
    else:
        prior_record, route = resume_scan_seed(reference, reference_path, position, previous)
        # Start from the last successful scan route for coverage. Recreate the correction view from
        # the original correction scan to avoid accumulating first-scan alignment errors across passes.
        source_geometry = detail if upper_corners else load_scan_geometry(verify_scan(prior_record))
        correction_paths = [check_record(row) for row in reference["route"]] if upper_corners else None
        paths = [check_record(row) for row in route]
        pair = capture_plate_pair(
            run, paths, capture, stages=(f"after_p{completed_pass}_initial", f"after_p{completed_pass}_correction"),
            check_cancel=check_cancel, calibration=reference.get("calibration"), bevel_direction=bevel_direction,
            resolve_initial_ik=True, correction_paths=correction_paths, align=lambda _, measured: registration(
                source_geometry, measured, allow_bevel_flip=True, use_design_section=upper_corners),
        )
    scan, measured = pair.correction, pair.geometry
    registration(detail, measured, allow_bevel_flip=bevel_direction is not None)
    validate_reference(reference_path, calib, position)
    check_record(reference_record)
    for touch in touches:
        check_record(touch)
    if per_pass:
        _pass_landmark_transforms(reference_path, reference_fit, position, remaining)
    if base_offsets is None and not upper_corners and not manual and remaining:
        root_posture = taught_postures(position, (1,), pass_records=records)[1]
        base_offsets = touch_offsets(reference_path, reference, detail, root_posture=root_posture)
    folder = None
    passes = {}
    if remaining:
        transform = _world_touch_transform(fitted, measured, reference=detail) if fitted is not None else None
        transforms, plate_section = (_pass_registration(reference, detail, scan, measured, reference_fit,
                                                         fitted_passes) if upper_corners else (None, None))
        retarget_orientations(position, postures, measured, offsets=base_offsets,
                              weld_direction=reference.get("weld_direction", "S->E"), plate_section=plate_section)
        folder, targets = scan_four_pass.write_four_pass_teaching(
            scan, None, orientations=_orientations(postures, position), position=position, passes=remaining,
            out_dir=run / "passes", archive=False, plate_offsets=base_offsets, plate_transform=transform,
            plate_postures=postures, plate_after_pass=completed_pass, wire_tcp_m=touch_wire(), plate_section=plate_section,
            plate_transforms=transforms, plate_initial_scan=pair.initial,
        )
        passes = {} if resume or per_pass else dict(records)
        for k in remaining:
            recipe = conditions[k] if resume else records[k]["recipe"]
            export = folder / f"pass_{k}.yaml"
            passes[k] = {**passes.get(k, {}), "recipe": recipe, "file": file_record(export),
                         "posture": file_record(postures[k]["source"]),
                         "review": targets[k].get("target_review_required", [])}
    check_cancel()
    result = ({"position": position, "reference": reference_record,
               "correction": reference["scan"], "manual_resume": True} if resume else dict(previous))
    result.pop("completed_root_review", None)
    result.pop("pose_mismatch_hold", None)
    result["touches"] = touches
    result["registration_frame"] = DESIGN_REGISTRATION_FRAME if upper_corners else None
    if bevel_direction is not None:
        result["bevel_direction_world"] = bevel_direction
    if upper_corners:
        result["reference_fit"] = reference_fit
    elif base_offsets is not None:
        result["reference_fit"] = reference_fit_record(touches, base_offsets, landmark=landmark)
    if previous_path is not None:
        result["previous"] = file_record(previous_path)
    path = run / "result.yaml"
    atomic_yaml(path, {**result, "passes": passes, "completed_pass": completed_pass,
                       "rescan_initial": scan_record(pair.initial), "rescan": scan_record(scan),
                       "rescan_route_alignment": pair.alignment, "pass_folder": str(folder) if folder else None,
                       "scan_route": [file_record(waypoint) for waypoint in pair.route]})
    return path
