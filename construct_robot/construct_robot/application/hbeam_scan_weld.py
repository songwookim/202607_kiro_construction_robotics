"""Per-joint H-beam scan references and touch fits, with individual pass targets."""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime
import fcntl
from hashlib import sha256
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
import yaml
from geometry_msgs.msg import Pose

from construct_robot.application.hbeam_sequence import init_move_step
from construct_robot.application.hbeam_pass_arrival import NODES, POSITIONS, WAIT_NODES, estimated_pass, tcp
from construct_robot.application.hbeam_p1_root import (
    OPENING_WAIT_LIFT_M,
    ROOT_APPROACH_SPEED_M_S,
    ROOT_START_STOP_SHORT_M,
    ROOT_TILT_DEG,
    ROOT_TILT_STATIONS,
    pivot_about_wire,
    wire_pivot_axis,
)
from construct_robot.application.hbeam_sensing import TOUCH_LABELS, read_report, write_report
from construct_robot.application.hbeam_weld_reference import source_record
from construct_robot.application.pass_postures import (
    HBEAM_PASSES, POSTURE_STATES, load_pass_posture_poses, posture_file, read_pass_posture_poses, save_pass_posture,
)
from construct_robot.application.tcp_calibration import stickout_tip_tcp_m
from construct_robot.application.welding_tasks import task_config_directory
from construct_robot.core.cartesian_path_common import named_tcp_linear_waypoints, pose_is_valid, slerp_quaternion
from construct_robot.core.hbeam_cap_surface import CAP_MODE
from construct_robot.core.hbeam_placement import MODEL_FRAME, fixed_transform
from construct_robot.core.scan_reference import SeamFrame, aim_from_tcp, matrix_quat, quat_matrix, unit
from construct_robot.io.teaching_yaml import atomic_yaml, teaching_config_dir

REFERENCE_SCHEMA = "construct_robot.hbeam_scan_weld_reference/1"
FIT_SCHEMA = "construct_robot.hbeam_scan_weld_fit/2"
TARGET_SCHEMA = "construct_robot.hbeam_scan_weld_target/2"
P2_FROM_P1_SCHEMA = "construct_robot.hbeam_p2_from_p1/1"
P2_GOAL_J_SCHEMA = "construct_robot.hbeam_p2_goal_j/1"
TAUGHT_GROOVE_SCHEMA = "construct_robot.hbeam_taught_groove/1"
TOUCH_SCHEMA = "hongik.kin_calib_poses/1"
TOUCH_ANGLE_TOLERANCE_DEG = .5
WEB_APPROACH_CHECK_STEP_M = .0005
WEB_CHECK_OUTWARD_M = .004
WEB_CHECK_TOWARD_SQUARE_M = .0009
WEB_CHECK_TILT_DEG = 7.
WEB_CHECK_HOLD_S = 3.
WEB_CHECK_PLAN_STEP_M = .00025


def checked_path(record):
    path = Path(record["path"])
    if source_record(path) != {key: record[key] for key in ("path", "sha256")}:
        raise ValueError(f"기록이 변경되었습니다 · {path.name}")
    return path


def _save(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_report(path, doc)
    return path


def reference_path(files):
    return files.work / "weld_reference.json"


def target_path(files, number):
    return files.work / f"weld_target_p{number}.json"


def invalidate_target(files, number):
    target_path(files, number).unlink(missing_ok=True)


def invalidate_targets(files):
    for number in HBEAM_PASSES[POSITIONS[files.joint]]:
        invalidate_target(files, number)


def _captured(files, path):
    path = Path(path).resolve(strict=True)
    result = read_report(path)
    if (path.name != "LAB_HBEAM_RESULT.json" or path.parent.parent != (files.work / "runs").resolve()
            or result.get("joint") != files.joint or result.get("dry_run")
            or (result.get("capture") or {}).get("status") != "OK"
            or Path(result.get("run_dir", "")).resolve() != path.parent):
        raise ValueError("선택한 용접부의 완료된 왕복 스캔이 필요합니다.")
    return path, result


def _request_signature(request, robot):
    spec = read_report(checked_path(request["joint_spec"]))
    robot = deepcopy(robot)
    beam = robot.find(f"link[@name='{MODEL_FRAME}']")
    if beam is not None:
        # The launch can supply the workpiece geometry through the planning scene.
        for shape in (*beam.findall("visual"), *beam.findall("collision")):
            beam.remove(shape)
    robot_xml = ET.canonicalize(ET.tostring(robot), strip_text=True).encode()
    return dict(base_frame=request["base_frame"], tcp_frame=request["tcp_frame"],
                scanner_wire=request["tcp_from_wire_mm"], mount=(request.get("sensor_mount") or {}).get("T_flange_opt_m"),
                model=spec["scene"]["model"]["sha256"], groove=spec["groove"], length_mm=spec["length_mm"],
                robot=sha256(robot_xml).hexdigest())


def _groove_frame(ends, normal):
    frame = SeamFrame.from_estimate(ends[1] - ends[0], normal)
    basis = np.eye(4)
    basis[:3, :3] = np.column_stack((frame.u, frame.w, frame.n))
    basis[:3, 3] = ends.mean(axis=0)
    return basis


def _taught_groove(joint):
    path = teaching_config_dir() / "hbeam_taught_grooves.yaml"
    record = source_record(path)
    doc = yaml.safe_load(checked_path(record).read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("schema") != TAUGHT_GROOVE_SCHEMA or joint not in doc.get("joints", {}):
        raise ValueError("H형강 패스 교시에 대한 홈 기준 좌표계를 확인하세요.")
    entry = doc["joints"][joint]
    ends = np.asarray(entry["root_centers_world_m"], float)
    if ends.shape != (2, 3) or not np.isfinite(ends).all() or np.linalg.norm(ends[1] - ends[0]) < .001:
        raise ValueError("H형강 교시 홈의 양끝 좌표가 유효하지 않습니다.")
    return _groove_frame(ends, entry["plate_normal_world"]), record


@dataclass(frozen=True)
class Scan:
    path: Path
    estimate: dict
    measured: dict
    request: dict
    signature: dict
    robot_sha256: str
    basis: np.ndarray
    world_from_base: np.ndarray
    sources: tuple


def _scan(files, path):
    path, result = _captured(files, path)
    run = path.parent
    source = result.get("end_estimate") or result.get("touch_candidate")
    if not source or checked_path(source) != run / "ends/end_estimate.json":
        raise ValueError("선택한 왕복 스캔의 끝점 계산을 먼저 완료하세요.")
    estimate = read_report(run / "ends/end_estimate.json")
    section = run / "ends/measured_joint.json"
    measured = read_report(section)
    request = estimate["request"]
    robot_source = source_record(run / "robot/robot_description.urdf")
    if (measured.get("joint_id") != files.joint
            or estimate["frame"] != measured["frame"] or estimate["frame"] != request["base_frame"]
            or not (estimate.get("endpoints_ready") or estimate.get("touch_ready"))):
        raise ValueError("스캔에서 용접부의 양끝과 좌표계를 확인할 수 없습니다.")
    ends = np.asarray([estimate["task_ends"][end]["point_base_mm"] for end in ("S", "E")], float) * .001
    if ends.shape != (2, 3) or not np.isfinite(ends).all() or np.linalg.norm(ends[1] - ends[0]) < .001:
        raise ValueError("스캔 끝점이 유효하지 않습니다.")
    basis = _groove_frame(ends, measured["centerline"]["n"])
    robot = ET.parse(Path(robot_source["path"])).getroot()
    world = fixed_transform(robot, "World", request["base_frame"])
    return Scan(path, estimate, measured, request, _request_signature(request, robot), robot_source["sha256"], basis, world,
                (source_record(path), source, source_record(section), robot_source, request["joint_spec"]))


def save_reference(files, path):
    scan = _scan(files, path)
    if scan.request.get("stage") != "pre_weld":
        raise ValueError("용접 전 왕복 스캔을 기준으로 지정하세요.")
    document = dict(schema=REFERENCE_SCHEMA, joint=files.joint, scan=scan.sources[0], sources=scan.sources)
    target = _save(reference_path(files), document)
    invalidate_targets(files)
    return target


def reference_result(files):
    reference = read_report(reference_path(files))
    if reference.get("schema") != REFERENCE_SCHEMA or reference.get("joint") != files.joint:
        raise ValueError("이 용접부의 용접 전 기준 스캔을 지정하세요.")
    for record in reference["sources"]:
        checked_path(record)
    return checked_path(reference["scan"])


@dataclass(frozen=True)
class CalibrationFiles:
    reference: Path
    posture: dict
    posture_source: dict
    calibration_posture: dict
    calibration_pass: int
    wire: np.ndarray
    records: Path
    fit: Path


def _same_weld_attitudes(first, second):
    return all(np.allclose(tcp(first["states"][state])[:3, :3], tcp(second["states"][state])[:3, :3],
                           atol=1e-8, rtol=0) for state in NODES.values())


def _pass_posture(files, number):
    position = POSITIONS[files.joint]
    if number not in HBEAM_PASSES[position]:
        raise ValueError("이 용접부의 패스 번호를 확인하세요.")
    posture = load_pass_posture_poses(position, f"hbeam_p{number}")
    if set(posture["states"]) != set(POSTURE_STATES):
        raise ValueError(f"{position} P{number} 용접 자세에 필요한 교시 상태가 빠져 있습니다.")
    return posture, source_record(posture["source"])


def calibration_files(files, number):
    position = POSITIONS[files.joint]
    posture, source = _pass_posture(files, number)
    reference = reference_result(files)
    owner, calibration_posture = number, source
    if number != 1 and posture_file(position, "hbeam_p1") is not None:
        first = load_pass_posture_poses(position, "hbeam_p1")
        if set(NODES.values()) <= first["states"].keys() and _same_weld_attitudes(first, posture):
            owner, calibration_posture = 1, source_record(first["source"])
    wire = stickout_tip_tcp_m()
    if not np.isfinite(wire).all() or wire[2] <= 0:
        raise ValueError("연결 탭의 H형강 와이어 돌출길이를 확인하세요.")
    stem = f"p{owner}_{source_record(reference)['sha256'][:12]}_{calibration_posture['sha256'][:12]}_{wire[2] * 1000:g}mm"
    folder = reference.parent / "weld_calibration"
    return CalibrationFiles(reference, posture, source, calibration_posture, owner, wire,
                            folder / f"{stem}.yaml", folder / f"{stem}_attitude.json")


def _attitude_error(rotation_a, rotation_b):
    value = (np.trace(rotation_a.T @ rotation_b) - 1.) / 2.
    return float(np.degrees(np.arccos(np.clip(value, -1., 1.))))


def weld_attitude(paths, label):
    end = ("start", "goal")[TOUCH_LABELS.index(label)]
    return paths.posture["states"][NODES[end]]


def _check_touch_attitude(paths, label, world_rotation):
    error = _attitude_error(tcp(weld_attitude(paths, label))[:3, :3], world_rotation)
    if error > TOUCH_ANGLE_TOLERANCE_DEG:
        end = "시작" if label == TOUCH_LABELS[0] else "끝"
        raise ValueError(f"P{paths.calibration_pass} {end} 용접자세와 토치 각도가 {error:.2f}° 다릅니다. "
                         f"{end} 용접자세에서 다시 기록하세요.")


def touch_wire_points_world(files, paths):
    """Return the wire centres from the selected pass's valid, uncorrected contact records."""
    if not paths.records.is_file():
        return {}
    scan = _scan(files, paths.reference)
    doc = yaml.safe_load(paths.records.read_text()) or {}
    if (doc.get("robot_description_sha256") != scan.robot_sha256
            or doc.get("base_frame") != scan.request["base_frame"] or doc.get("tcp_frame") != scan.request["tcp_frame"]):
        return {}
    latest = {row["label"]: row for row in doc.get("records", [])}
    points = {}
    wire = np.r_[paths.wire, 1.]
    for label in TOUCH_LABELS:
        if label in latest:
            try:
                world_tcp = scan.world_from_base @ _matrix(latest[label]["T_base_tcp"])
                _check_touch_attitude(paths, label, world_tcp[:3, :3])
            except (KeyError, ValueError):
                continue
            points[label] = (world_tcp @ wire)[:3]
    return points


def valid_touch_labels(files, paths):
    return set(touch_wire_points_world(files, paths))


def invalidate_calibrated_targets(files, paths):
    # Each target points at its exact fit; load_targets also checks the hashes.
    for number in HBEAM_PASSES[POSITIONS[files.joint]]:
        target = read_report(target_path(files, number)).get("path")
        if target and read_report(Path(target)).get("fit", {}).get("path") == str(paths.fit.resolve()):
            invalidate_target(files, number)


def _matrix(data):
    matrix = np.asarray(data, float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1])
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-7)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1)):
        raise ValueError("보정 변환이 유효하지 않습니다.")
    return matrix.copy()


@contextmanager
def touch_lock(paths):
    paths.records.parent.mkdir(parents=True, exist_ok=True)
    with paths.records.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def save_touch_sample(files, number, label, names, positions, world_tcp, robot_description, *, captured_at=None):
    """Store the running GUI's post-standstill FK in the baseline's datum frame."""
    if label not in TOUCH_LABELS:
        raise ValueError("접촉점 이름이 올바르지 않습니다.")
    paths = calibration_files(files, number)
    scan = _scan(files, paths.reference)
    robot_hash = sha256(robot_description.encode()).hexdigest()
    if robot_hash != scan.robot_sha256:
        raise ValueError("기준 스캔과 접촉 기록에 사용한 로봇 모델이 다릅니다.")
    ordered = tuple(f"right_manipulator_joint{i}" for i in range(1, 7))
    measured = dict(zip(names, positions, strict=True))
    if len(names) != len(ordered) or set(measured) != set(ordered) or not np.isfinite(tuple(measured.values())).all():
        raise ValueError("오른팔의 최신 관절값을 확인할 수 없습니다.")
    world_tcp = _matrix(world_tcp)
    _check_touch_attitude(paths, label, world_tcp[:3, :3])
    T = np.linalg.solve(scan.world_from_base, world_tcp)
    metadata = dict(schema=TOUCH_SCHEMA, base_frame=scan.request["base_frame"], tcp_frame=scan.request["tcp_frame"],
                    robot_description_sha256=robot_hash)
    with touch_lock(paths):
        doc = yaml.safe_load(paths.records.read_text()) if paths.records.is_file() else dict(metadata, records=[])
        if not isinstance(doc, dict) or any(doc.get(key) != value for key, value in metadata.items()):
            raise ValueError("기존 접촉 기록의 좌표계 또는 로봇 모델이 다릅니다.")
        timestamp = captured_at if captured_at is not None else datetime.now()
        doc["records"].append(dict(label=label, time=timestamp.astimezone().isoformat(), T_base_tcp=T.tolist(),
                                   joints_deg=np.degrees([measured[name] for name in ordered]).tolist()))
        atomic_yaml(paths.records, doc, allow_unicode=True)
        invalidate_calibrated_targets(files, paths)
    return paths.records


def fit_pass(files, number=1):
    paths = calibration_files(files, number)
    with touch_lock(paths):
        return _fit_points(files, paths)


def _fit_points(files, paths):
    from hongik_scan_ros import lab_hbeam_touch as touch

    scan = _scan(files, paths.reference)
    vertices = touch.scan_points(paths.reference, "groove_top")
    records = touch.touch_points(paths.records, TOUCH_LABELS, paths.wire, tcp_frame=scan.request["tcp_frame"],
                                 base_frame=scan.request["base_frame"])
    if records["robot_description_sha256"] != scan.robot_sha256:
        raise ValueError("기준 스캔과 접촉 기록에 사용한 로봇 모델이 다릅니다.")
    source, observed = vertices["points_m"], records["tips_m"]
    rotations = records["rotations"]
    for label, rotation in zip(TOUCH_LABELS, rotations, strict=True):
        _check_touch_attitude(paths, label, scan.world_from_base[:3, :3] @ rotation)
    if (source[1] - source[0]) @ (observed[1] - observed[0]) < 0:
        observed, rotations = observed[::-1], rotations[::-1]
    initial = touch.rigid_from_two_points(source, observed)[0]
    axis = paths.wire / np.linalg.norm(paths.wire)
    seated = [touch.wire_points(vertices, i, initial[:3, :3].T @ rotation @ axis)
              for i, rotation in enumerate(rotations)]
    transform, metrics = touch.rigid_from_two_points(seated, observed)
    doc = dict(schema=FIT_SCHEMA, joint=files.joint, pass_index=paths.calibration_pass, scan=scan.sources[0],
               posture=paths.calibration_posture, records=source_record(paths.records), wire_tcp_m=paths.wire.tolist(),
               base_from_scan=_matrix(transform).tolist(), metrics=metrics)
    target = _save(paths.fit, doc)
    invalidate_calibrated_targets(files, paths)
    return target, doc


def load_fit(files, number=1):
    paths = calibration_files(files, number)
    fit = read_report(paths.fit)
    if (fit.get("schema") != FIT_SCHEMA or fit.get("joint") != files.joint or fit.get("pass_index") != paths.calibration_pass
            or fit["scan"] != source_record(paths.reference) or fit["posture"] != paths.calibration_posture
            or fit["wire_tcp_m"] != paths.wire.tolist() or checked_path(fit["records"]) != paths.records.resolve()):
        raise ValueError(f"{POSITIONS[files.joint]} P{number} 용접자세에서 양끝을 기록하고 2점 보정을 계산하세요.")
    return paths, fit


def load_target_fit(files, number):
    """Use the P1 scan calibration with the selected pass's own teaching."""
    paths, fit = load_fit(files, 1)
    if number != 1:
        posture, source = _pass_posture(files, number)
        paths = replace(paths, posture=posture, posture_source=source)
    return paths, fit


def check_scan_inputs(files, number, *, require_saved_p1=False):
    load_target_fit(files, number)
    if number == 2:
        if require_saved_p1:
            _, p1, _ = _active_p1_target(files)
            _p2_from_p1_document(files, p1)
        else:
            _p2_goal_reference(files.joint)


def _check_scan_setup(reference, current):
    labels = dict(base_frame="베이스 좌표계", tcp_frame="TCP 좌표계", scanner_wire="스캔 와이어",
                  mount="센서 장착", model="시험체 설계", groove="홈 단면", length_mm="용접부 길이", robot="로봇 모델")
    if changed := [label for key, label in labels.items() if reference[key] != current[key]]:
        raise ValueError("기준과 현재 스캔의 설정이 다릅니다 · " + ", ".join(changed))


def _move(reference, current):
    if float(reference.basis[:3, 0] @ current.basis[:3, 0]) <= 0 or float(reference.basis[:3, 2] @ current.basis[:3, 2]) <= 0:
        raise ValueError("기준과 현재 스캔의 용접선 또는 판면 방향이 다릅니다.")
    return current.basis @ np.linalg.inv(reference.basis)


def _pose_mm(value):
    pose = _matrix(value)
    pose[:3, 3] *= .001
    return pose


def _root_source(scan):
    estimate = estimated_pass(scan.estimate, scan.measured, scan.request, scan.path.parent)
    programme = read_report(checked_path(scan.request["source_programme"]))
    arrival = programme["arrival"]
    if len(estimate["passes"]) != 1 or arrival["pass_role"] != "root":
        raise ValueError("기준 스캔에서 기존 루트 용접선을 불러올 수 없습니다.")
    row = estimate["passes"][0]
    travel = row["weld_direction"]["travel"].split("->")
    if set(travel) != {"S", "E"}:
        raise ValueError("기준 스캔의 용접 방향을 확인하세요.")
    aim = {}
    for end, station in zip(NODES, travel, strict=True):
        pose = _pose_mm(row[f"{end}_tcp_pose_base_mm"])
        aim[station] = pose[:3, 3] + float(arrival["nozzle_to_point_mm"]) * .001 * pose[:3, 2]
    return aim


def _travel(tips, axis):
    start, goal = tips.values()
    span = float((goal - start) @ axis)
    if abs(span) < .001:
        raise ValueError("H형강 패스 교시에서 용접 진행 방향을 확인할 수 없습니다.")
    return ("S", "E") if span > 0 else ("E", "S")


def _wire_tips(poses, wire):
    return {end: pose[:3, 3] + pose[:3, :3] @ wire for end, pose in poses.items()}


def _end_poses(states):
    return {end: tcp(states[name]) for end, name in NODES.items()}


def _wire_pose(pose, wire):
    result = pose.copy()
    result[:3, 3] += pose[:3, :3] @ wire
    return result


@dataclass(frozen=True)
class P2GoalReference:
    station: str
    p1_wire_from_j_wire: np.ndarray
    source: dict


def _p2_goal_reference(joint):
    path = task_config_directory(POSITIONS[joint]) / "hbeam_p2_goal_reference.yaml"
    source = source_record(path)
    try:
        doc = yaml.safe_load(checked_path(source).read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"{POSITIONS[joint]} P2 끝점의 J 기준을 읽을 수 없습니다.") from error
    if (not isinstance(doc, dict) or doc.get("schema") != P2_GOAL_J_SCHEMA
            or doc.get("joint") != joint or doc.get("station") not in ("S", "E")):
        raise ValueError(f"{POSITIONS[joint]} P2 끝점의 J 기준을 확인하세요.")
    wire = np.asarray(doc["wire_tcp_m"], float)
    if wire.shape != (3,) or not np.isfinite(wire).all() or wire[2] <= 0:
        raise ValueError(f"{POSITIONS[joint]} P2 J 기준의 와이어 돌출길이가 유효하지 않습니다.")
    p1, j = (_wire_pose(tcp(dict(doc[key], group="right_manipulator")), wire)
             for key in ("p1_reference_tcp_world", "j_tcp_world"))
    return P2GoalReference(doc["station"], _matrix(np.linalg.solve(p1, j)), source)


def _relative_pass_poses(root, placed_root, other, wire, axis, root_stations, p2_goal):
    by_station = dict(zip(root_stations, NODES, strict=True))
    start_station, goal_station = _travel(_wire_tips(other, wire), axis)
    if goal_station != p2_goal.station:
        raise ValueError("P2 교시 진행 방향의 끝점이 J 기준의 물리적 끝점과 다릅니다.")
    start_root = by_station[start_station]
    start = placed_root[start_root] @ np.linalg.solve(root[start_root], other["start"])
    # Preserve the measured wire-end layout when the cutter's stick-out changes.
    goal = _wire_pose(placed_root[by_station[goal_station]], wire) @ p2_goal.p1_wire_from_j_wire
    goal[:3, 3] -= goal[:3, :3] @ wire
    return {"start": start, "goal": goal}


def _pass_at_scan(files, number, paths, current, taught_groove, p2_goal):
    """Transfer the taught layout using the same root and physical ends for both passes."""
    saved = _end_poses(paths.posture["states"])
    root = saved
    if number == 2:
        root_rows = load_pass_posture_poses(POSITIONS[files.joint], "hbeam_p1")["states"]
        root = _end_poses(root_rows)
    root_tips = _wire_tips(root, paths.wire)
    axis = taught_groove[:3, 0]
    stations = _travel(root_tips, axis)
    orientation_to_scan = current.basis[:3, :3] @ taught_groove[:3, :3].T
    angles = {end: orientation_to_scan @ pose[:3, :3] for end, pose in root.items()}
    if files.joint == "top_flange":
        from construct_robot.application.hbeam_p1_root import corner_targets

        corners = corner_targets(current.path, current.measured, angles, {"travel": "->".join(stations)},
                                 paths.wire, keep_attitude=True)
        root_at_scan = {end: target["poses"][0][0] for end, target in corners.items()}
    else:
        aims = _root_source(current)
        root_at_scan = {}
        for end, station in zip(NODES, stations, strict=True):
            # Use the scanned end station and root depth, with the taught offset toward the column.
            across = (root_tips[end] - taught_groove[:3, 3]) @ taught_groove[:3, 1]
            pose = np.eye(4)
            pose[:3, :3] = angles[end]
            tip = aims[station] + across * current.basis[:3, 1]
            pose[:3, 3] = tip - angles[end] @ paths.wire
            root_at_scan[end] = pose
    if number == 1:
        return root_at_scan
    return _relative_pass_poses(root, root_at_scan, saved, paths.wire, axis, stations, p2_goal)


def _scanner_wire(request):
    return _matrix(request["tcp_from_wire_mm"])[:3, 3] * .001


def prepare_p2_estimate(files, capture):
    """Register the post-weld scan against the P1 scan that produced the active targets."""
    capture, _ = _captured(files, capture)
    paths, fit = load_target_fit(files, 2)
    _, p1, p1_source = _active_p1_target(files)
    p2 = _p2_from_p1_document(files, p1)
    calibration = _scan(files, paths.reference)
    reference, base_correction = _scan_and_correction(files, calibration, fit, p1)
    request_path = capture.parent / "ends/request.json"
    request = read_report(request_path)
    robot = ET.parse(capture.parent / "robot/robot_description.urdf").getroot()
    _check_scan_setup(reference.signature, _request_signature(request, robot))
    if set(request["captures"]) & set(reference.request["captures"]):
        raise ValueError("P2에는 같은 용접부의 별도 왕복 스캔이 필요합니다.")
    world_from_scan = reference.world_from_base @ base_correction
    poses = {end: np.linalg.solve(world_from_scan, pose) for end, pose in _end_poses(p2["states"]).items()}
    frozen = capture.parent / "weld_baseline"
    measured = deepcopy(reference.measured)
    measured["endpoints_ready"] = True
    # A single observed end with a fixed design length locates both stations.
    # The design fit of the stable material is kept in its original position.
    if candidate := reference.estimate.get("touch_candidate"):
        shift = np.asarray(candidate["translation_m"], float)
        for end in measured["ends"].values():
            end["point_m"] = (np.asarray(end["point_m"]) + shift).tolist()
            end["s_m"] += float(np.asarray(measured["centerline"].get("station_axis",
                                                                  end["boundary_normal"])) @ shift)
            end["boundary_offset_m"] += float(np.asarray(end["boundary_normal"]) @ shift)
    section = _save(frozen / "measured_joint.json", measured)
    row = dict(pass_index=2, tcp_frame=request["tcp_frame"],
               current_wire_reference={"tcp_from_wire_mm": request["tcp_from_wire_mm"]})
    # The scan programme's nominal wire can differ from the cutting recipe.
    # Keep the same wire end in the estimator and convert back at export.
    for end, pose in poses.items():
        pose[:3, 3] = (pose[:3, 3] + pose[:3, :3] @ (paths.wire - _scanner_wire(request))) * 1000
        row[f"{end}_tcp_pose_base_mm"] = pose.tolist()
    previous = _save(frozen / "programme.json", dict(frame=request["base_frame"], request=reference.request,
                     measured_joint_file=str(section), passes=[{"pass_index": 1, "tcp_frame": row["tcp_frame"],
                     "current_wire_reference": row["current_wire_reference"]}, row], completed_pass_index=0))
    spec = read_report(Path(request["joint_spec"]["path"]))["rough"]
    sigmas = np.asarray([spec[f"sigma_{axis}_m"] for axis in ("along", "across", "normal")])
    prior = np.sqrt((reference.basis[:3, :3] ** 2) @ sigmas ** 2)
    provenance = _save(frozen / "sources.json", dict(reference=reference.sources, fit=source_record(paths.fit),
                                                     p1_target=p1_source, pass_posture=p2["pass_posture"],
                                                     root_posture=p2["root_posture"], taught_groove=p2["taught_groove"],
                                                     p2_goal_reference=p2["p2_goal_reference"],
                                                     previous=source_record(previous),
                                                     section=source_record(section)))
    _save(request_path, dict(request, stage="post_weld", completed_pass_index=1, previous=str(previous),
                            rescan_surface_options={**(request.get("rescan_surface_options") or {}), "mode": CAP_MODE},
                            rescan_placement_prior=dict(translation_sigma_m=prior.tolist(),
                            rotation_sigma_rad=spec["tilt_sigma_rad"], source="placed H-beam design")))
    return provenance


def write_targets(files, capture, number):
    paths, fit = load_target_fit(files, number)
    reference, now = _scan(files, paths.reference), _scan(files, capture)
    doc = _target_document(files, reference, now, number, paths, fit)
    saved = _save(now.path.parent / f"weld_pass_{number}.json", doc)
    _save(target_path(files, number), source_record(saved))
    return saved, doc


def _pass_states(posture):
    return {name: dict(pose, names=list(pose["names"]), positions=list(pose["positions"]),
                       position_m=list(pose["position_m"]), orientation_xyzw=list(pose["orientation_xyzw"]))
            for name, pose in posture["states"].items()}


def _set_endpoint(states, end, target, wait):
    for state, pose in ((NODES[end], target), (WAIT_NODES[end], wait)):
        pose = _matrix(pose)
        states[state].update(position_m=pose[:3, 3].tolist(), orientation_xyzw=matrix_quat(pose[:3, :3]).tolist())


def relative_p2_states(root, placed_root_states, cap, wire, axis, p2_goal):
    """Put the taught cap START and measured J GOAL on the new physical P1 ends."""
    states = _pass_states(cap)
    root_poses = _end_poses(root["states"])
    placed_root = _end_poses(placed_root_states)
    cap_poses = _end_poses(states)
    stations = _travel(_wire_tips(root_poses, wire), axis)
    targets = _relative_pass_poses(root_poses, placed_root, cap_poses, wire, axis, stations, p2_goal)
    for end, target in targets.items():
        wait = target @ np.linalg.solve(cap_poses[end], tcp(states[WAIT_NODES[end]]))
        _set_endpoint(states, end, target, wait)
    return states


def _p2_from_p1_document(files, p1):
    position = POSITIONS[files.joint]
    root = load_pass_posture_poses(position, "hbeam_p1")
    cap, cap_source = _pass_posture(files, 2)
    taught_groove, groove_source = _taught_groove(files.joint)
    if p1["root_posture"] != source_record(root["source"]) or p1["taught_groove"] != groove_source:
        raise ValueError("P1 교시 또는 홈 기준이 변경되었습니다. P1 목표를 다시 계산하세요.")
    p2_goal = _p2_goal_reference(files.joint)
    states = relative_p2_states(root, p1["states"], cap, np.asarray(p1["wire_tcp_m"], float),
                                taught_groove[:3, 0], p2_goal)
    inputs = {key: p1[key] for key in ("scan", "reference", "fit", "root_posture", "taught_groove",
                                      "normal_world", "wire_tcp_m")}
    return dict(schema=P2_FROM_P1_SCHEMA, joint=files.joint, pass_index=2, after_root=False,
                pass_posture=cap_source, p2_goal_reference=p2_goal.source, states=states, **inputs)


def _active_p1_target(files):
    receipt_path = target_path(files, 1)
    receipt = read_report(receipt_path)
    root_path, p1 = load_targets(files, 1, for_weld=True)
    if receipt != source_record(root_path) or receipt != read_report(receipt_path):
        raise ValueError("P1 목표가 갱신되었습니다. P2 목표를 다시 계산하세요.")
    return root_path, p1, receipt


def write_p2_from_p1(files):
    """Save the cap layout derived from the latest valid P1 beside its scan."""
    root_path, p1, receipt = _active_p1_target(files)
    p2 = _p2_from_p1_document(files, p1)
    if receipt != source_record(root_path) or receipt != read_report(target_path(files, 1)):
        raise ValueError("P1 목표가 갱신되었습니다. P2 목표를 다시 계산하세요.")
    p2["root_target"] = receipt
    path = root_path.with_name("weld_pass_2_from_p1.json")
    if read_report(path) != p2:
        _save(path, p2)
    return path, p2


def saved_posture_name(number):
    return f"hbeam_saved_p{number}"


def load_saved_targets(position, number, *, required=True):
    """Load the selected Apply preset, independently of the current scan session."""
    path = posture_file(position, saved_posture_name(number))
    if path is None:
        if required:
            raise ValueError(f"{position} P{number}의 저장된 보정 목표가 없습니다.")
        return None
    try:
        posture = read_pass_posture_poses(path)
    except yaml.YAMLError as error:
        raise ValueError(f"{position} P{number}의 저장된 보정 목표를 읽을 수 없습니다 · {path.name}") from error
    target = posture.get("hbeam_saved_target") or {}
    if (not isinstance(target, dict) or POSITIONS.get(target.get("joint")) != position or target.get("pass_index") != number
            or set(posture["states"]) != set(POSTURE_STATES)):
        raise ValueError(f"{position} P{number}의 저장된 보정 목표를 확인하세요 · {path.name}")
    return path, dict(target, states=posture["states"])


def save_apply_targets(files, capture):
    """Save P1 and its J-based P2 as Apply presets from an explicitly selected P1 scan."""
    capture, _ = _captured(files, capture)
    p1_path, p1 = load_targets(files, 1, capture=capture, for_weld=True,
                               receipt=source_record(capture.parent / "weld_pass_1.json"))
    p2 = _p2_from_p1_document(files, p1)
    keys = ("joint", "pass_index", "normal_world", "wire_tcp_m", "root_approach", "web_root_approach",
            "p2_goal_reference")
    source = source_record(p1_path)
    position = POSITIONS[files.joint]
    return tuple(save_pass_posture(position, saved_posture_name(number), target["states"],
                                  metadata={"hbeam_saved_target": dict(p1_source=source, **{
                                      key: target[key] for key in keys if key in target
                                  })})
                 for number, target in enumerate((p1, p2), 1))


def preview_pass_targets(files, capture):
    """Compare both layouts on a pre-weld scan with the same P1 calibration."""
    paths, fit = load_fit(files, 1)
    reference, now = _scan(files, paths.reference), _scan(files, capture)
    if now.request["stage"] != "pre_weld":
        raise ValueError("P1/P2 배치 비교에는 용접 전 스캔이 필요합니다.")
    p1 = _target_document(files, reference, now, 1, paths, fit)
    return {1: p1, 2: _p2_from_p1_document(files, p1)}


def _target_document(files, reference, now, number, paths, fit):
    _check_scan_setup(reference.signature, now.signature)
    taught_groove, groove_source = _taught_groove(files.joint)
    p2_goal = _p2_goal_reference(files.joint) if number == 2 else None
    base_correction = _matrix(fit["base_from_scan"])
    post = now.request["stage"] == "post_weld"
    extra = ()
    cap_approach = None
    p1_source = None
    if post:
        baseline = now.path.parent / "weld_baseline/sources.json"
        inputs = read_report(baseline)
        registration = now.estimate.get("rescan_correction", {})
        if (number != 2 or inputs.get("fit") != source_record(paths.fit)
                or inputs.get("pass_posture") != paths.posture_source
                or inputs.get("taught_groove") != groove_source
                or not registration.get("applied") or registration.get("reference_estimate") != inputs.get("previous")):
            raise ValueError("P2 용접부의 기준과 보정이 일치하는 비드 재스캔이 필요합니다.")
        root = load_pass_posture_poses(POSITIONS[files.joint], "hbeam_p1")
        if inputs.get("root_posture") != source_record(root["source"]):
            raise ValueError("P1 교시가 변경되었습니다. P2 목표점을 다시 계산하세요.")
        if inputs.get("p2_goal_reference") != p2_goal.source:
            raise ValueError("J 끝점 기준을 반영하려면 P1 후 스캔에서 P2 분석을 다시 실행하세요.")
        _, p1, p1_source = _active_p1_target(files)
        if inputs.get("p1_target") != p1_source:
            raise ValueError("최신 P1 목표를 기준으로 P1 후 스캔에서 P2 분석을 다시 실행하세요.")
        p1_scan, base_correction = _scan_and_correction(files, reference, fit, p1)
        if inputs.get("reference") != list(p1_scan.sources):
            raise ValueError("P1 왕복 스캔 기록이 변경되었습니다. P2 분석을 다시 실행하세요.")
        extra = tuple(inputs[key] for key in ("previous", "section", "root_posture", "p1_target")) + (source_record(baseline),)
        for source in extra:
            checked_path(source)
        move = _pose_mm(now.estimate["rescan_registration"]["D_base_mm"])
        row = next((row for row in now.estimate["passes"] if row["pass_index"] == 2), None)
        if row is None:
            raise ValueError("재스캔에서 P2 비드 위치를 읽지 못했습니다.")
        support = row.get("rescan_correction", {}).get("ends", {})
        if any(support.get(end, {}).get("method") != CAP_MODE
               or support[end].get("lateral_shift_m") != 0. for end in NODES):
            raise ValueError("1G·3G P2 캡에는 양끝의 채워진 비드 관측이 필요합니다. P1 후 스캔에서 P2 분석을 다시 실행하세요.")
        cap_approach = dict(speed_m_s=ROOT_APPROACH_SPEED_M_S, ends=support)
        aims = {end: _pose_mm(row[f"{end}_tcp_pose_base_mm"]) for end in NODES}
        for pose in aims.values():
            pose[:3, 3] += pose[:3, :3] @ (_scanner_wire(now.request) - paths.wire)
    else:
        move = _move(reference, now)
        aims = _pass_at_scan(files, number, paths, now, taught_groove, p2_goal)
    world_from_scan = now.world_from_base @ move @ base_correction @ np.linalg.inv(move)
    root_approach = None
    normal_scan = now.basis[:3, 2]
    if files.joint == "top_flange" and number == 1:
        from construct_robot.application.hbeam_p1_root import groove_sections, wait_above_opening

        sections, along, normal_scan = groove_sections(now.measured)
        root_approach = dict(sections_world_m=(sections @ world_from_scan[:3, :3].T + world_from_scan[:3, 3]).tolist(),
                             speed_m_s=ROOT_APPROACH_SPEED_M_S)
    states = _pass_states(paths.posture)
    for end, name in NODES.items():
        target = world_from_scan @ aims[end]
        wait = WAIT_NODES[end]
        if root_approach is not None:
            wait_pose = world_from_scan @ wait_above_opening(aims[end], paths.wire, sections, along, normal_scan)
        elif cap_approach is not None:
            wait_pose = target.copy()
            wait_pose[:3, 3] += OPENING_WAIT_LIFT_M * (world_from_scan[:3, :3] @ normal_scan)
        else:
            wait_pose = target @ np.linalg.solve(tcp(states[name]), tcp(states[wait]))
        _set_endpoint(states, end, target, wait_pose)
    normal = world_from_scan[:3, :3] @ normal_scan
    root_source = (source_record(load_pass_posture_poses(POSITIONS[files.joint], "hbeam_p1")["source"])
                   if number == 2 else paths.posture_source)
    doc = dict(schema=TARGET_SCHEMA, joint=files.joint, pass_index=number, after_root=post, root_posture=root_source,
               pass_posture=paths.posture_source, taught_groove=groove_source,
               reference=source_record(reference_path(files)), fit=source_record(paths.fit), scan=now.sources[0],
               sources=[*now.sources, *extra], states=states, normal_world=normal.tolist(), wire_tcp_m=paths.wire.tolist(),
               warnings=now.estimate.get("warnings", []))
    if p2_goal is not None:
        doc["p2_goal_reference"] = p2_goal.source
    if root_approach is not None:
        doc["root_approach"] = root_approach
    if cap_approach is not None:
        doc["cap_approach"] = cap_approach
        doc["p1_target"] = p1_source
    if files.joint == "web" and number == 1:
        _set_web_root_waits(doc, now.measured["section_planes"]["top"], world_from_scan)
    return doc


def load_targets(files, number, *, capture=None, for_weld=False, receipt=None):
    paths, fit = load_target_fit(files, number)
    if receipt is None:
        receipt = read_report(target_path(files, number))
    if not receipt:
        raise ValueError(f"{POSITIONS[files.joint]} P{number}의 왕복 스캔과 목표점 계산을 먼저 실행하세요.")
    path = checked_path(receipt)
    doc = read_report(path)
    if (doc.get("schema") != TARGET_SCHEMA or doc.get("joint") != files.joint or doc.get("pass_index") != number
            or doc["reference"] != source_record(reference_path(files)) or doc["fit"] != source_record(paths.fit)
            or doc["pass_posture"] != paths.posture_source
            or (capture is not None and doc["scan"] != source_record(capture))):
        raise ValueError("기준·보정·스캔이 변경되었습니다. 해당 패스의 목표점을 다시 계산하세요.")
    if for_weld and bool(doc["after_root"]) != (number == 2):
        raise ValueError(f"P{number} 용접에는 {'P1 용접 후' if number == 2 else '용접 전'} 자체 왕복 스캔이 필요합니다.")
    root = load_pass_posture_poses(POSITIONS[files.joint], "hbeam_p1")
    if doc["root_posture"] != source_record(root["source"]):
        raise ValueError("P1 교시가 변경되었습니다. 목표점을 다시 계산하세요.")
    for record in doc["sources"]:
        checked_path(record)
    _, groove_source = _taught_groove(files.joint)
    stale_j = number == 2 and doc.get("p2_goal_reference") != _p2_goal_reference(files.joint).source
    if doc.get("taught_groove") != groove_source or stale_j:
        if doc["after_root"]:
            raise ValueError("교시 홈 또는 J 끝점 기준을 반영하려면 P1 후 스캔에서 P2 분석을 다시 실행하세요.")
        reference = _scan(files, paths.reference)
        now = _scan(files, checked_path(doc["scan"]))
        return path, _target_document(files, reference, now, number, paths, fit)
    if files.joint == "top_flange" and number == 1 and not doc.get("root_approach"):
        raise ValueError("1G P1 개구부 접근을 반영하려면 선택 스캔으로 목표를 다시 계산하세요.")
    if files.joint == "web" and number == 1 and (doc.get("web_root_approach") or {}).get("axis") != "wire":
        now, world_from_scan = _target_scan_frame(files, paths, fit, doc)
        _set_web_root_waits(doc, now.measured["section_planes"]["top"], world_from_scan)
    if number == 2 and doc["after_root"]:
        if not doc.get("cap_approach"):
            raise ValueError("P1 후 스캔에서 P2 분석을 다시 실행해 캡 비드와 접근을 계산하세요.")
        current_p1 = read_report(target_path(files, 1))
        if not current_p1 or doc.get("p1_target") != current_p1:
            raise ValueError("최신 P1 목표를 기준으로 P1 후 스캔에서 P2 분석을 다시 실행하세요.")
    return path, doc


def _scan_and_correction(files, reference, fit, target):
    now = _scan(files, checked_path(target["scan"]))
    _check_scan_setup(reference.signature, now.signature)
    move = _move(reference, now)
    return now, move @ _matrix(fit["base_from_scan"]) @ np.linalg.inv(move)


def _target_scan_frame(files, paths, fit, target):
    now, correction = _scan_and_correction(files, _scan(files, paths.reference), fit, target)
    return now, now.world_from_base @ correction


def _set_web_root_waits(target, top, world_from_scan):
    """Withdraw along the wire until its tip clears the measured lip."""
    lip_normal = world_from_scan[:3, :3] @ np.asarray(top["N"], float)
    lip_offset = float(top["c"]) + lip_normal @ world_from_scan[:3, 3]
    clearance = OPENING_WAIT_LIFT_M * np.linalg.norm(lip_normal)
    wire = np.asarray(target["wire_tcp_m"], float)
    wire_direction = unit(wire)
    for end, name in NODES.items():
        state = target["states"][name]
        pose = tcp(state)
        outward = -(pose[:3, :3] @ wire_direction)
        projection = float(lip_normal @ outward)
        if not np.isfinite([projection, lip_offset]).all() or projection <= 1e-8:
            raise ValueError(f"3G P1 {end.upper()} 와이어 축이 개구부 바깥으로 이어지지 않습니다.")
        wire_tip = pose[:3, 3] + pose[:3, :3] @ wire
        to_lip = float(lip_offset - lip_normal @ wire_tip)
        distance = (max(0., to_lip) + clearance) / projection
        wait = target["states"][WAIT_NODES[end]]
        wait.update(position_m=(pose[:3, 3] + distance * outward).tolist(),
                    orientation_xyzw=list(state["orientation_xyzw"]))
    target["web_root_approach"] = dict(axis="wire", speed_m_s=ROOT_APPROACH_SPEED_M_S)


def web_approach_check_target(files, target):
    """Create the temporary, no-arc 3G P1 approach-check poses in the fitted groove frame."""
    if files.joint != "web" or not target.get("web_root_approach"):
        raise ValueError("3G P1 스캔 목표를 선택하세요.")
    paths, fit = load_fit(files, 1)
    now, world_from_scan = _target_scan_frame(files, paths, fit, target)
    planes = now.measured["section_planes"]
    cross_sign = -np.asarray(planes["square"]["N"], float) @ now.basis[:3, 1]
    if not np.isfinite(cross_sign) or abs(cross_sign) < 1e-8:
        raise ValueError("3G 홈 단면에서 수직벽 방향을 확인할 수 없습니다.")
    basis = world_from_scan[:3, :3] @ now.basis[:3, :3]
    along, across, normal = basis.T
    offset = WEB_CHECK_OUTWARD_M * normal + np.sign(cross_sign) * WEB_CHECK_TOWARD_SQUARE_M * across
    wire = np.asarray(target["wire_tcp_m"], float)
    direction_tcp = unit(wire)
    scan_from_world = np.linalg.inv(world_from_scan)
    check_target = deepcopy(target)
    for name in NODES.values():
        original = tcp(target["states"][name])
        wire_direction = original[:3, :3] @ direction_tcp
        tilt = -np.clip(np.degrees(np.arctan2(wire_direction @ across, -(wire_direction @ normal))),
                        -WEB_CHECK_TILT_DEG, WEB_CHECK_TILT_DEG)
        pose = pivot_about_wire(original, wire, along, tilt)
        pose[:3, 3] += offset
        check_tip = (scan_from_world @ pose @ np.r_[wire, 1.])[:3]
        sides = {face: np.asarray(planes[face]["N"]) @ check_tip - float(planes[face]["c"])
                 for face in ("top", "square", "bevel")}
        if not (sides["top"] < 0. and sides["square"] > 0. and sides["bevel"] > 0.):
            raise ValueError("3G P1 확인점이 스캔한 홈 개구부 범위를 벗어납니다.")
        check_target["states"][name].update(position_m=pose[:3, 3].tolist(),
                                            orientation_xyzw=matrix_quat(pose[:3, :3]).tolist())
    _set_web_root_waits(check_target, planes["top"], world_from_scan)
    return check_target


def _state_pose(state):
    pose = Pose()
    for axis, value in zip("xyz", state["position_m"], strict=True):
        setattr(pose.position, axis, float(value))
    for axis, value in zip("xyzw", state["orientation_xyzw"], strict=True):
        setattr(pose.orientation, axis, float(value))
    return pose


def scan_entry(target):
    return target.get("root_approach") or target.get("web_root_approach") or target.get("cap_approach")


def _root_pivot_axis(target, wire):
    sections = (target.get("root_approach") or {}).get("sections_world_m")
    if sections is None:
        return None
    states = target["states"]
    return wire_pivot_axis(tcp(states[NODES["start"]]), tcp(states[NODES["goal"]]), wire,
                           np.asarray(sections, float))


def _pose_from_transform(transform):
    return _state_pose(dict(position_m=transform[:3, 3], orientation_xyzw=matrix_quat(transform[:3, :3])))


def entry_motion(target, end):
    """The same local approach for verification and production."""
    entry = scan_entry(target)
    states = target["states"]
    wait = _state_pose(states[WAIT_NODES[end]])
    nominal = _state_pose(states[NODES[end]])
    stop_short = 0.
    if end == "start" and target.get("root_approach"):
        wire = np.asarray(target.get("wire_tcp_m", ()), float)
        if (axis := _root_pivot_axis(target, wire)) is not None:
            wait = _pose_from_transform(pivot_about_wire(tcp(states[WAIT_NODES[end]]), wire, axis, ROOT_TILT_DEG[0]))
            nominal = _pose_from_transform(pivot_about_wire(tcp(states[NODES[end]]), wire, axis, ROOT_TILT_DEG[0]))
            stop_short = ROOT_START_STOP_SHORT_M
    approach_end = deepcopy(nominal)
    approach_end.position.z += stop_short
    points = (wait, approach_end)
    opening_normal = entry.get("opening_normal_world")
    if target.get("root_approach") or opening_normal is not None:
        # Align above the lip, then descend along the opening normal.
        up = np.asarray([0., 0., 1.] if opening_normal is None else opening_normal, dtype=float)
        before, end_point = (np.asarray([getattr(pose.position, axis) for axis in "xyz"]) for pose in points)
        overhead = end_point + ((before - end_point) @ up) * up
        if np.linalg.norm(overhead - before) > 1e-9:
            aligned = deepcopy(approach_end)
            for axis, value in zip("xyz", overhead, strict=True):
                setattr(aligned.position, axis, float(value))
            points = (wait, aligned, approach_end)
    return dict(points=points, interpolation_step=.002, tcp_speed_m_s=float(entry["speed_m_s"]),
                start_touch_nominal=nominal, stop_short_m=stop_short,
                collision_checking=True, touch_guard=True, capture_touch_joint_edge=True,
                continue_after_touch=False, accept_initial_touch=False, allow_initial_touch_motion=False)


def _tilt_root_weld(motion, target):
    wire = np.asarray(target["wire_tcp_m"], float)
    axis = _root_pivot_axis(target, wire)
    start, goal = (tcp(target["states"][state]) for state in NODES.values())
    first = start[:3, 3] + start[:3, :3] @ wire
    seam = goal[:3, 3] + goal[:3, :3] @ wire - first

    def tilted(matrix, fraction):
        angle = np.interp(fraction, ROOT_TILT_STATIONS, ROOT_TILT_DEG)
        return _pose_from_transform(pivot_about_wire(matrix, wire, axis, angle))

    if motion.get("weld_weave_enabled"):
        def tilt_waypoint(pose):
            matrix = np.eye(4)
            matrix[:3, :3] = quat_matrix([getattr(pose.orientation, a) for a in "xyzw"])
            matrix[:3, 3] = [getattr(pose.position, a) for a in "xyz"]
            fraction = (matrix[:3, 3] + matrix[:3, :3] @ wire - first) @ seam / (seam @ seam)
            return tilted(matrix, fraction)

        motion["points"] = tuple(tilt_waypoint(pose) for pose in motion["points"])
        motion["usable_weld_points"] = tuple(tilt_waypoint(pose) for pose in motion["usable_weld_points"])
        return

    first_q, last_q = (_state_pose(target["states"][name]).orientation for name in NODES.values())
    count = int(np.ceil(np.linalg.norm(seam) / .002)) + 1
    stations = np.unique(np.r_[np.linspace(0., 1., count), ROOT_TILT_STATIONS])
    points = []
    for station in stations:
        matrix = np.eye(4)
        matrix[:3, :3] = quat_matrix(slerp_quaternion(first_q, last_q, station))
        matrix[:3, 3] = first + station * seam - matrix[:3, :3] @ wire
        points.append(tilted(matrix, station))
    lead_out = motion["points"][-1:] if motion.get("lead_out_mm", 0.) > 1e-6 else ()
    motion["points"] = (*points, *lead_out)
    motion["usable_weld_points"] = tuple(points)


def configure_weld_entry(steps, target):
    """Use the same scan approach before ARC and reverse it at the measured goal."""
    if not scan_entry(target):
        return steps
    stages = {row.get("weld_scenario_stage"): row for row in steps}
    contact, wait, exit_step = (stages[stage] for stage in ("start_contact", "start_wait", "goal_wait"))
    path = entry_motion(target, "start")
    start = _state_pose(target["states"][NODES["start"]])
    motion = stages["weld_motion"]
    # A cleared entry must join the actual ARC start. The selected H-beam passes have zero lead-in.
    actual_start = motion["points"][0]
    if (not np.allclose([getattr(start.position, a) for a in "xyz"],
                        [getattr(actual_start.position, a) for a in "xyz"], rtol=0, atol=1e-6)
            or not np.isclose(abs(sum(getattr(start.orientation, a) * getattr(actual_start.orientation, a)
                                     for a in "xyzw")), 1., rtol=0, atol=1e-6)):
        raise ValueError("H형강 스캔 접근점과 ARC 시작 자세가 다릅니다. 선택 패스의 시작점과 리드인을 확인하세요.")
    contact.update(path, path_kind="hbeam_scan_entry_to_weld_start",
                   continue_after_touch=True, hbeam_scan_entry=True)
    wait.update(touch_guard=True, continue_after_touch=False, use_joint_planning=True, hbeam_scan_entry=True)
    if target.get("web_root_approach") and wait.get("tcp_pose") != path["points"][0]:
        wait.update(tcp_pose=path["points"][0], resolve_target_tcp_ik=True)
    if path["stop_short_m"]:
        nominal = path["start_touch_nominal"]
        wait.update(tcp_pose=path["points"][0], resolve_target_tcp_ik=True)
        _tilt_root_weld(motion, target)
        motion.update(usable_seam_start=nominal, lead_start=nominal)
        if hot_start := stages.get("custom_hot_start"):
            hot_start["expected_start_tcp"] = nominal
    retreat = entry_motion(target, "goal")
    # From the actual end, lift first; never return to the nominal contact on exit.
    exit_step.update(type="motion", points=tuple(reversed(retreat["points"][:-1])),
                     path_kind="hbeam_scan_goal_to_wait", tcp_speed_m_s=retreat["tcp_speed_m_s"],
                     interpolation_step=retreat["interpolation_step"], collision_checking=True, hbeam_scan_exit=True)
    return [row for row in steps if row.get("weld_scenario_stage") != "start_safe"]


@contextmanager
def endpoint_touch_enable(host, check):
    """Keep the Fastech guard live for the move and preserve the operator's output state."""
    from construct_robot.application.scan_start_touch import fresh_touch_state, touch_ready_error

    state = host.fastech_previous_state
    if state is None or not state.connected or not state.digital_out:
        raise RuntimeError("Fastech 접촉센싱 출력 상태를 확인할 수 없습니다.")
    restore_off = not state.digital_out[0]
    check()
    if restore_off and (error := touch_ready_error(host)):
        raise RuntimeError(error)
    try:
        if restore_off:
            ok, reason = host._set_fastech_output_sync(0, True)
            if not ok:
                raise RuntimeError(f"Fastech DO0 ON 확인 실패 · {reason}")
        if fresh_touch_state(host.node, time.monotonic()) is not False:
            raise RuntimeError("접근 전에 새 Fastech 접촉 OFF 신호를 확인해야 합니다.")
        check()
        yield
    finally:
        if restore_off:
            ok, reason = host._set_fastech_output_sync(0, False)
            if not ok:
                raise RuntimeError(f"Fastech DO0 OFF 복원 실패 · {reason}")


def move_endpoint(host, target, end, initial, scale, *, check, progress, verify_target=None,
                  execute=True, collision_checking=True, approach_check=False):
    """Plan Initial, WAIT and the final TCP line before sending any trajectory."""
    node = host.node
    group = "right_manipulator"
    started = time.monotonic()
    if approach_check and not target.get("web_root_approach"):
        raise ValueError("3G P1 스캔 목표를 선택하세요.")

    def plan(label, action):
        check()
        tick = time.monotonic()
        progress(f"{label} 계획 중")
        try:
            return action()
        finally:
            progress(f"{label} 계산 {time.monotonic() - tick:.2f} s")

    if node.node_touch_input_states.get("right") is not False:
        raise RuntimeError("와이어를 이격하고 Fastech 접촉 OFF를 확인하세요.")
    if verify_target is not None:
        verify_target()
    names, q, _, _ = plan("현재 관절 상태 확인", lambda: node.capture_measured_teaching_snapshot(group, "hbeam_endpoint"))
    if approach_check:
        valid, contacts, _ = plan("출발 자세 충돌 검사", lambda: node.check_state_validity(group, names, q, timeout=1.0))
        if not valid:
            raise RuntimeError("현재 자세 MoveIt 충돌 · " + (" · ".join(contacts[:3]) or "출발 상태 검사 거절"))
    measured = dict(zip(names, q, strict=True))
    init = init_move_step(initial, scale, measured)
    states = target["states"]
    entry = scan_entry(target)
    route = entry_motion(target, end) if entry else None
    # The opening route is checked before any transfer, including the torch and bracket at WAIT.
    planning_options = {} if entry or collision_checking else {"hbeam_endpoint_no_collision": True}
    init.update(planning_options)
    wait_name = WAIT_NODES[end]
    wait = states[wait_name]
    wait_step = dict(pose_name="hbeam_endpoint_wait", pose_label="START WAIT" if end == "start" else "GOAL WAIT",
                     planning_group=group, joint_names=wait["names"], positions=wait["positions"],
                     tcp_pose=route["points"][0] if route else _state_pose(wait), use_joint_planning=True,
                     velocity_scale=scale, touch_guard=True, **planning_options)

    def run(action, step, send):
        check()
        ok, message = action(step, send)
        if not ok:
            if send and step is approach and entry and "stopped by Fastech DI0" in message:
                edge = getattr(node, "touch_guard_edge_pose", None)
                if edge is not None and pose_is_valid(edge):
                    wire = np.asarray(target["wire_tcp_m"])
                    touch = aim_from_tcp([getattr(edge.position, axis) for axis in "xyz"],
                                         [getattr(edge.orientation, axis) for axis in "xyzw"], wire)
                    target_tcp = tcp(states[NODES[end]])
                    delta_mm = (touch - target_tcp[:3, 3] - target_tcp[:3, :3] @ wire) * 1000
                    xyz = ", ".join(f"{value:+.2f}" for value in delta_mm)
                    height = float(delta_mm @ target["normal_world"])
                    message += f" · 접촉 − 목표 World ({xyz}) mm · 단면 법선 {height:+.2f} mm"
            raise RuntimeError(message)
        return message

    initial_joints = dict(zip(init["joint_names"], init["positions"], strict=True))
    wait_step["positions"] = plan(f"{wait_step['pose_label']} 관절해", lambda: node.resolve_hbeam_wait(wait_step, initial_joints))
    distance = max(abs(measured[name] - initial_joints[name]) for name in initial_joints)
    transfers = []
    previous = measured
    for step in ([init] if distance >= .001 else []) + [wait_step]:
        trajectory = plan(step["pose_label"], lambda: node.plan_hbeam_joint_transfer(step, previous, check))
        joints = trajectory.joint_trajectory
        previous = dict(zip(joints.joint_names, joints.points[-1].positions, strict=True))
        transfers.append(dict(step, hbeam_joint_plan=trajectory, touch_guard=True))
    q = [previous[name] for name in names]
    current = node._fk_pose_for_joints(group, names, q)
    goal = _state_pose(states[NODES[end]])
    approach = dict(planning_group=group, points=named_tcp_linear_waypoints(current, goal),
                    start_joint_positions=q, velocity_scale=scale, interpolation_step=.002,
                    path_kind=f"H형강 P{target['pass_index']} {end.upper()} 접근", touch_guard=True,
                    reuse_approved_plan=True, hbeam_plan=True, **planning_options)
    if route:
        approach.update(route, points=(current, *route["points"][1:]))
    if approach_check:
        approach.update(points=(current, goal, current), interpolation_step=WEB_CHECK_PLAN_STEP_M,
                        waypoint_hold_s=(0., WEB_CHECK_HOLD_S, 0.),
                        path_kind=f"3G P1 {end.upper()} 접근 확인 · 왕복")
    if target.get("web_root_approach"):
        fraction = plan("와이어 축 충돌 구간 확인", lambda: node.hbeam_approach_fraction(
            group, names, q, goal, WEB_APPROACH_CHECK_STEP_M))
        if not np.isfinite(fraction) or not 0. <= fraction <= 1.:
            raise RuntimeError("3G 와이어 축 진입 거리 계산 결과가 유효하지 않습니다.")
        if fraction < 1.:
            travel = np.linalg.norm([getattr(goal.position, axis) - getattr(current.position, axis) for axis in "xyz"])
            remaining_mm = 1000. * travel * (1. - fraction)
            raise RuntimeError(f"{end.upper()} 정위치 진입 차단 · MoveIt 경로가 목표 전 {remaining_mm:.2f} mm까지 계산됨")
    label = "진입·정지·후퇴" if approach_check else "WAIT → TCP 접근"
    plan(label, lambda: run(node.run_sequence_cartesian_motion, approach, False))
    progress(f"전체 접근 계획 완료 · {time.monotonic() - started:.2f} s")
    if not execute:
        return "전체 접근 계획 완료"
    with endpoint_touch_enable(host, check):
        for step in transfers:
            if verify_target is not None:
                verify_target()
            progress(run(node.run_sequence_named_pose, step, True))
        check()
        if verify_target is not None:
            verify_target()
        node.require_hbeam_plan_start(names, q)
        progress(run(node.run_sequence_cartesian_motion, approach, True))
    if approach_check:
        return f"확인점에서 {WEB_CHECK_HOLD_S:g}초 정지 후 대기점 복귀 완료"
    if route and route["stop_short_m"]:
        return f"목표 {route['stop_short_m'] * 1000:g} mm 위 접근점 도착 · 와이어 접촉 없음"
    return "목표 도착"
