"""Experimental H-beam scan, touch, and cap state. All writes use its own session."""

from copy import deepcopy
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from construct_robot.application import hbeam_scan_weld as scans
from construct_robot.application import hongik_hbeam_program as program
from construct_robot.application.hbeam_p1_root import (
    OPENING_WAIT_LIFT_M, ROOT_APPROACH_SPEED_M_S, groove_sections, wait_above_opening,
)
from construct_robot.application.hbeam_scan_fixture import DESIGN_ID, POCKET_ID
from construct_robot.application.hbeam_pass_arrival import NODES, WAIT_NODES, tcp
from construct_robot.application.hbeam_sensing import HBeamFiles, _touch_view, read_report, write_report
from construct_robot.application.hbeam_weld_reference import source_record
from construct_robot.application.pass_postures import POSTURE_STATES, load_pass_posture_poses
from construct_robot.core.hbeam_cap_surface import CAP_MODE, cap_landing
from construct_robot.core.hbeam_placement import fixed_transform
from construct_robot.core.scan_reference import matrix_quat
from construct_robot.io.teaching_yaml import atomic_yaml

SESSION = Path.home() / "scan_data" / "hongik_hbeam_development"
LABEL = {"start": "시작", "goal": "끝"}
GEOMETRY_RULES = {"top_flange": "hbeam_corner_landmarks/2", "web": "hbeam_corner_landmarks/1"}
LANDMARK_LABELS = {"1G": "상판–베벨면 윗모서리", "3G": "루트면–기둥면 모서리"}
LANDMARK_FIELDS = {"top_flange": "groove_top_m", "web": "square_root_m"}
DATUM_FIELDS = {"top_flange": ("square_root_m", "floor"), "web": ("groove_top_m", "top")}
VIEW_ANGLE_TOL_DEG = .2
VIEW_STANDOFF_TOL_MM = 1.
# operator 2026-11-28: the Hongik planner takes the wrist branch, tool yaw, pitch and standoff but chooses the
# incidence across / tilt itself (the margin maximum moved 23.77 -> 21.55 deg between two runs of one specimen), so
# those only have to stay this close to the reference; a smaller difference beyond VIEW_ANGLE_TOL_DEG is a note
VIEW_INCIDENCE_TOL_DEG = 5.
APPLY_CORRECTED_SCHEMA = "construct_robot.hongik_hbeam_apply_corrected/1"
CAP_SURFACE_COMPARISON = "cap_surface_comparison.json"


def load_reference(files):
    return scans._scan(files, scans.reference_result(files))


def save_reference(files, capture):
    path = scans.save_reference(files, capture)
    (files.work / "root_complete.json").unlink(missing_ok=True)
    return path


def _touch_file(files, number):
    name = "bevel_lip_touch" if files.joint == "top_flange" else "corner_touch"
    return files.work / f"{name}_p{number}.json"


def _config(files, setup, number):
    return setup["positions"][scans.POSITIONS[files.joint]]["passes"][str(number)]


def touch_state(files, setup, number):
    scan = load_reference(files)
    binding = dict(geometry_rule=GEOMETRY_RULES[files.joint], landmark=LANDMARK_FIELDS[files.joint],
                   reference=scan.sources[0], posture=_config(files, setup, number)["source"],
                   root_posture=_config(files, setup, 1)["source"])
    result = read_report(_touch_file(files, number))
    if any(result.get(key) != value for key, value in binding.items()):
        return scan, dict(binding, ends={})
    return scan, result


def pass_ends_by_root(files, setup, number, wire):
    """Match the selected pass's poses to the physical P1 start and goal."""
    root = scans._wire_tips(scans._end_poses(_config(files, setup, 1)["states"]), wire)
    selected = scans._wire_tips(scans._end_poses(_config(files, setup, number)["states"]), wire)
    direction = root["goal"] - root["start"]
    axis = direction / np.linalg.norm(direction)
    if scans._travel(selected, axis)[0] == "S":
        return {"start": "start", "goal": "goal"}
    return {"start": "goal", "goal": "start"}


def calibration_pass(files, setup, number, wire):
    """Share 3G contacts when both physical ends have matching torch attitudes."""
    if files.joint != "web" or number != 2:
        return number
    root, cap = (scans._end_poses(_config(files, setup, k)["states"]) for k in (1, 2))
    mapping = pass_ends_by_root(files, setup, 2, wire)
    if all(scans._attitude_error(root[end][:3, :3], cap[cap_end][:3, :3]) <= scans.TOUCH_ANGLE_TOLERANCE_DEG
           for end, cap_end in mapping.items()):
        return 1
    return number


def _calibration_file(files, setup, number, wire):
    """The corner-touch file of the calibration pass, or - without a valid touch fit - its scan-only fit."""
    number = calibration_pass(files, setup, number, wire)
    _reference, _result, touched = _touch_fitted(files, setup, number, wire)
    return _touch_file(files, number) if touched else _scan_only_file(files, number)


def _scan_only_file(files, number):
    return files.work / f"scan_only_fit_p{number}.json"


def _touch_fitted(files, setup, number, wire):
    reference, result = touch_state(files, setup, number)
    touched = (bool(result.get("fit")) and set(result.get("ends", {})) == set(NODES)
               and result.get("wire_tcp_m") == list(wire))
    return reference, result, touched


def _scan_only_fit(files, setup, number, wire, reference):
    """Operator 2026-11-28: no corner touch for this pass - use the scan as measured (base_from_scan = identity,
    the same recipe relation as a touch fit). Written once per reference / posture / wire, so its record stays
    stable for the targets that cite it."""
    binding = dict(geometry_rule=GEOMETRY_RULES[files.joint], landmark=LANDMARK_FIELDS[files.joint],
                   reference=reference.sources[0], posture=_config(files, setup, number)["source"],
                   root_posture=_config(files, setup, 1)["source"])
    path = _scan_only_file(files, number)
    saved = read_report(path)
    if saved.get("registration") == "scan_only" and saved.get("wire_tcp_m") == list(wire) and all(
            saved.get(key) == value for key, value in binding.items()):
        return saved
    document = dict(binding, registration="scan_only", wire_tcp_m=list(wire), ends={},
                    fit=_fit_pass(files, setup, number, wire, reference, None))
    write_report(path, document)
    return document


def record_touch(files, setup, number, end, measured, robot_xml, wire):
    """Sample a root corner with the calibration pass's torch attitude."""
    number = calibration_pass(files, setup, number, wire)
    reference, result = touch_state(files, setup, number)
    scans._check_scan_setup(reference.signature, scans._request_signature(reference.request, ET.fromstring(robot_xml)))
    record = _config(files, setup, number)
    pass_end = pass_ends_by_root(files, setup, number, wire)[end]
    target = tcp(record["states"][NODES[pass_end]])
    actual = tcp(measured)
    error = scans._attitude_error(target[:3, :3], actual[:3, :3])
    if error > scans.TOUCH_ANGLE_TOLERANCE_DEG:
        raise ValueError(f"P{number} {LABEL[end]}의 교시 토치 각도와 {error:.2f}° 다릅니다.")
    if result.get("wire_tcp_m") != list(wire):
        result["ends"] = {}
    result["wire_tcp_m"] = list(wire)
    result["ends"][end] = measured
    result.pop("fit", None)
    write_report(_touch_file(files, number), result)


def fit_touch(files, setup, number, wire):
    number = calibration_pass(files, setup, number, wire)
    reference, result = touch_state(files, setup, number)
    if set(result["ends"]) != set(NODES) or result.get("wire_tcp_m") != list(wire):
        landmark = LANDMARK_LABELS[scans.POSITIONS[files.joint]]
        raise ValueError(f"P{number} 자세로 {landmark}의 시작·끝을 기록하세요.")
    result["fit"] = _fit_pass(files, setup, number, wire, reference, result["ends"])
    write_report(_touch_file(files, number), result)
    scans.invalidate_target(files, number)
    if number == 1:
        scans.invalidate_target(files, 2)
        (files.work / "root_complete.json").unlink(missing_ok=True)
    return result["fit"]["metrics"]


def rebind_touch(files, setup, number, wire):
    """Operator 2026-11-28 (wire 20 -> 23 mm): keep the recorded corner touches (the arm's measured poses) and fit them
    again against the CURRENT reference scan and wire. Valid only while the specimen has not moved since the
    touches. Returns the fit metrics, or None when this pass has no complete touch record in its own posture."""
    number = calibration_pass(files, setup, number, wire)
    reference = load_reference(files)
    path = _touch_file(files, number)
    result = read_report(path)
    if set(result.get("ends", {})) != set(NODES) or result.get("posture") != _config(files, setup, number)["source"]:
        return None
    result.update(geometry_rule=GEOMETRY_RULES[files.joint], landmark=LANDMARK_FIELDS[files.joint],
                  reference=reference.sources[0], root_posture=_config(files, setup, 1)["source"],
                  wire_tcp_m=list(wire), rebound_from=dict(reference=result.get("reference"),
                                                           wire_tcp_m=result.get("wire_tcp_m")))
    result.pop("fit", None)
    write_report(path, result)
    return fit_touch(files, setup, number, wire)


def scan_registration(files, scan, fit):
    """base_from_scan of one capture. 1G pre-weld scans: the capture's own raw-point registration (operator
    2026-11-28: the estimate is not repeatable - 9 mm off at 04:47, 1.8 mm at 05:26 on one unmoved specimen - and
    the corner-touch fit only undid the reference scan's error); anything else: the corner-touch / scan-only fit."""
    request = getattr(scan, "request", None) or {}
    if files.joint == "top_flange" and request.get("stage") == "pre_weld" and getattr(scan, "path", None) is not None:
        from construct_robot.application.hbeam_raw_groove import registration

        transform = scans._matrix(registration(scan.path)["base_from_scan"])
        if candidate := scan.estimate.get("touch_candidate"):
            transform[:3, 3] -= transform[:3, :3] @ np.asarray(candidate["translation_m"], float)   # callers add it
        return transform
    return scans._matrix(fit["base_from_scan"])


def _section_ends(scan, field):
    sections = scan.measured["sections"]
    if len(sections) < 2:
        raise ValueError("용접부 양끝의 기준 단면이 필요합니다.")
    points = np.asarray([sections[0][field], sections[-1][field]], dtype=float)
    if candidate := scan.estimate.get("touch_candidate"):
        points += candidate["translation_m"]
    if points.shape != (2, 3) or not np.isfinite(points).all():
        raise ValueError("용접부 모서리의 양끝 좌표가 유효하지 않습니다.")
    return points


def _registration_frame(files, scan):
    edge, face = DATUM_FIELDS[files.joint]
    normal = np.asarray(scan.measured["section_planes"][face]["N"], dtype=float)
    if normal @ scan.basis[:3, 2] < 0:
        normal = -normal
    return scans._groove_frame(_section_ends(scan, edge), normal)


def _registered_frame(files, reference, current):
    baseline, active = (_registration_frame(files, scan) for scan in (reference, current))
    if any(baseline[:3, axis] @ active[:3, axis] <= 0. for axis in (0, 2)):
        raise ValueError("기준과 현재 스캔의 모서리 진행 방향 또는 판면 방향이 다릅니다.")
    return active


def _root_aim(files, scan):
    column_corner = _section_ends(scan, "square_root_m")
    if files.joint == "web":
        return column_corner
    bevel_corner = _section_ends(scan, "bevel_root_m")
    floor_centre = (column_corner + bevel_corner) / 2.
    return (floor_centre + bevel_corner) / 2.


def _recipe_normal(files, setup, reference):
    model = _physical_design(reference.request)
    normal = model["joints"][files.joint]["normal_model"]
    setup_placement = setup["positions"][scans.POSITIONS[files.joint]]["placement"]["T_base_model"]
    placement = scans._matrix(setup_placement)
    return reference.world_from_base[:3, :3] @ placement[:3, :3] @ normal


def _fit_pass(files, setup, number, wire, reference, ends):
    """`ends` None: the scan-only fit (no corner touch)."""
    root = _config(files, setup, 1)
    record = _config(files, setup, number)
    imported_root = scans._wire_tips(scans._end_poses(root["states"]), wire)
    imported_world = np.asarray([imported_root[end] for end in NODES])
    datum = _registration_frame(files, reference)
    base_rotation, base_origin = reference.world_from_base[:3, :3], reference.world_from_base[:3, 3]
    landmarks = _section_ends(reference, LANDMARK_FIELDS[files.joint])
    root_aim = _root_aim(files, reference)
    if (base_rotation @ (root_aim[1] - root_aim[0])) @ (imported_world[1] - imported_world[0]) < 0.:
        landmarks, root_aim = landmarks[::-1], root_aim[::-1]
    if ends is None:
        correction = np.eye(4)
        metrics = dict(rule="scan only: no corner touch, the scan is used as measured", rotation_deg=0.,
                       translation_at_midpoint_mm=[0., 0., 0.])
    else:
        from hongik_scan_ros import lab_hbeam_touch as touch

        recorded = scans._wire_tips({end: tcp(ends[end]) for end in NODES}, wire)
        recorded_world = np.asarray([recorded[end] for end in NODES])
        recorded_base = (recorded_world - base_origin) @ base_rotation
        if (landmarks[1] - landmarks[0]) @ (recorded_base[1] - recorded_base[0]) <= 0.:
            raise ValueError("모서리 시작점과 끝점이 14번 교시 진행 방향과 맞는지 확인하세요.")
        correction, metrics = touch.rigid_from_two_points(landmarks, recorded_base)

    # Both passes use the same specimen geometry and imported relative recipe.
    # The posture's contact fit is applied only when this geometry is executed.
    recipe = scans._groove_frame(imported_world, _recipe_normal(files, setup, reference))
    aimed = scans._groove_frame(root_aim, datum[:3, 2])
    recipe_to_datum = datum[:3, :3].T @ aimed[:3, :3] @ recipe[:3, :3].T
    local_root = dict(zip(NODES, (root_aim - datum[:3, 3]) @ datum[:3, :3], strict=True))
    targets = {}
    for root_end, pass_end in pass_ends_by_root(files, setup, number, wire).items():
        pose = tcp(record["states"][NODES[pass_end]])
        wire_tip = pose[:3, 3] + pose[:3, :3] @ wire
        pose[:3, :3] = recipe_to_datum @ pose[:3, :3]
        target_tip = local_root[root_end] + recipe_to_datum @ (wire_tip - imported_root[root_end])
        pose[:3, 3] = target_tip - pose[:3, :3] @ wire
        targets[pass_end] = scans._matrix(pose).tolist()
    weave = record["weave_direction"]
    seam_weave = (recipe_to_datum @ weave).tolist() if weave is not None else None
    return dict(base_from_scan=scans._matrix(correction).tolist(), tcp_in_seam=targets,
                weave_in_seam=seam_weave, metrics=metrics)


def require_fit(files, setup, number, wire):
    calibrates_with = calibration_pass(files, setup, number, wire)
    reference, result, touched = _touch_fitted(files, setup, calibrates_with, wire)
    if not touched:
        # operator 2026-11-28: a missing corner touch no longer stops the run - the scan is used as measured
        result = _scan_only_fit(files, setup, calibrates_with, wire, reference)
    fit = result["fit"]
    if calibrates_with != number:
        fit = _fit_pass(files, setup, number, wire, reference, result["ends"] if touched else None)
    return reference, fit


def registration_note(files, setup, number, wire):
    """'' with a corner-touch fit, else the operator note that the scan is used without one."""
    if number == 1 and weld_truth_anchor(files, setup, 1, wire) is not None:
        return "1G P1 목표 = 정답 자세 + 원시 점으로 잰 홈 이동 (추정기·모서리 터치 정합 미사용)"
    calibrates_with = calibration_pass(files, setup, number, wire)
    if _touch_fitted(files, setup, calibrates_with, wire)[2]:
        return ""
    position = scans.POSITIONS[files.joint]
    return f"{position} P{calibrates_with} 모서리 터치 보정 없음 · 스캔값 그대로 목표 계산"


def _scan_view(path):
    """How a capture's scan looked at the joint (its run_log.json plan) - the fields of
    hongik_scan_ros.lab_hbeam_touch.scan_view, read here because the GUI process has the ROS hongik_scan_ros
    package without lab_hbeam_touch (only the development tool's environment has it)."""
    result = read_report(Path(path).expanduser().resolve())
    capture = read_report(Path(result["run_dir"]) / "capture.json")
    plan = read_report(Path(capture["out_dir"]) / "run_log.json")["plan"]
    arm = plan["arm_configuration"]
    pitch = (plan.get("view_pitch") or {}).get("chosen_deg")
    return dict(arm_configuration=str(arm["chosen"]), tool_yaw_along_SE=int(arm["tool_yaw_along_SE"]),
                incidence_across_deg=float(plan["incidence_across_deg"]),
                incidence_tilt_deg=float(plan.get("incidence_tilt_deg") or 0.),
                pitch_deg=None if pitch is None else float(pitch),
                leg_pitch_deg=(plan.get("view_pitch") or {}).get("per_end"),
                standoff_mm=float((plan.get("capture_standoff") or {}).get("chosen_m")) * 1e3)


def _fixed_1g_view(path):
    actual = _scan_view(path)
    if legs := actual["leg_pitch_deg"]:
        if abs(float(legs["S"]) - float(legs["E"])) > VIEW_ANGLE_TOL_DEG:
            raise ValueError("1G 보정에는 왕복 모두 같은 각도의 스캔이 필요합니다.")
        pitch = (float(legs["S"]) + float(legs["E"])) / 2.
    else:
        pitch = float(actual["pitch_deg"])
    return dict(arm_configuration=actual["arm_configuration"], tool_yaw_along_SE=actual["tool_yaw_along_SE"],
                standoff_mm=actual["standoff_mm"], pitch_deg=pitch,
                incidence_across_deg=actual["incidence_across_deg"], incidence_tilt_deg=actual["incidence_tilt_deg"])


def _require_same_view(files, reference, capture):
    """Raise unless the capture views the joint as the reference did; returns '' or the note of an accepted
    incidence difference (1G)."""
    if _touch_view(reference) != _touch_view(capture):
        raise ValueError("기준 스캔의 손목 구성과 스캐너 방향을 사용하세요.")
    if files.joint != "top_flange":
        return ""
    before, after = map(_fixed_1g_view, (reference, capture))
    angles = ("pitch_deg", "incidence_across_deg", "incidence_tilt_deg")
    incidence = ("incidence_across_deg", "incidence_tilt_deg")
    text = (f"거리 {before['standoff_mm']:.1f} → {after['standoff_mm']:.1f} mm · 피치/횡각/기울기 "
            f"{[round(before[key], 2) for key in angles]} → {[round(after[key], 2) for key in angles]}°")
    if (abs(before["standoff_mm"] - after["standoff_mm"]) > VIEW_STANDOFF_TOL_MM
            or abs(before["pitch_deg"] - after["pitch_deg"]) > VIEW_ANGLE_TOL_DEG
            or any(abs(before[key] - after[key]) > VIEW_INCIDENCE_TOL_DEG for key in incidence)):
        raise ValueError(f"1G 기준 스캔과 관측 조건이 다릅니다 · {text}")
    if any(abs(before[key] - after[key]) > VIEW_ANGLE_TOL_DEG for key in incidence):
        return f"1G 스캔 입사각이 기준과 다름 (계획기 선택, {VIEW_INCIDENCE_TOL_DEG:g}° 이내 허용) · {text}"
    return ""


def view_note(files, capture):
    """'' or the note of the capture's accepted view difference from the joint's reference scan."""
    return _require_same_view(files, load_reference(files).path, capture)


def scan_inputs(files, setup, prior=None):
    """Give the Hongik planner a local datum and a compatible laser viewing branch."""
    files.work.mkdir(parents=True, exist_ok=True)
    position = scans.POSITIONS[files.joint]
    info = setup["positions"][position]
    placement = deepcopy(info["placement"])
    family = info["view"]
    if prior is not None:
        spec = read_report(scans.checked_path(prior.request["joint_spec"]))
        supplied = read_report(scans.checked_path(spec["global_input"]))
        if files.joint == "top_flange":
            # Use the same optical path declaration for the fixed specimen. The measured current datum still drives P1/P2.
            placement, family = supplied, _fixed_1g_view(prior.path)
        else:
            fit = prior.measured["placement"]
            transform = np.eye(4)
            transform[:3, :3], transform[:3, 3] = fit["R"], fit["t_m"]
            placement["T_base_model"] = (scans._matrix(transform) @ scans._matrix(supplied["T_base_model"])).tolist()
            placement["reference_points_m"] = {
                key: (np.asarray(prior.estimate["task_ends"][end]["point_base_mm"]) * .001).tolist()
                for key, end in (("a", "S"), ("b", "E"))}
            placement["source"] = f"Hongik development · {prior.path.parent.name}"
            family, yaw = _touch_view(prior.path)
            family = dict(arm_configuration=family, tool_yaw_along_SE=yaw)
    digest = sha256(json.dumps([placement, family], sort_keys=True).encode()).hexdigest()[:12]
    placement_file = files.placement.with_name(f"{files.joint}_{digest}.json")
    write_report(placement_file, placement)
    view_path = placement_file.with_name(placement_file.stem + "_view.json")
    write_report(view_path, dict(joint=files.joint, scan_view=family))
    reference = info["scan_reference"]
    atomic_yaml(files.reference, dict(schema="hongik.cell_reference_posture/1", joint_names=reference["names"],
                joints_rad=reference["positions_rad"], joints_deg=np.degrees(reference["positions_rad"]).tolist(),
                source="14번 시퀀스의 작업장 통과 자세", job=str(view_path)))
    return placement_file, view_path


def _move_ends(states, targets):
    states = deepcopy(states)
    for end, matrix in targets.items():
        pose = scans._matrix(matrix)
        states[NODES[end]].update(position_m=pose[:3, 3].tolist(), orientation_xyzw=matrix_quat(pose[:3, :3]).tolist())
    return states


def _target_fit_number(files, number, *, from_root=False):
    # The automatic 1G cap carries its own taught TCP poses on the calibrated P1 seam.
    return 1 if from_root or files.joint == "top_flange" else number


def _target(files, setup, number, capture, wire, states, sources, weave, *, cap_rescan=None, p2_from_root=None,
            tip_bias=None):
    path = capture.parent / f"development_p{number}.json"
    fit_number = _target_fit_number(files, number, from_root=p2_from_root is not None)
    fit = _calibration_file(files, setup, fit_number, wire)
    document = dict(geometry_rule=GEOMETRY_RULES[files.joint], joint=files.joint, pass_index=number, capture=source_record(capture),
                    reference=source_record(scans.reference_path(files)), posture=_config(files, setup, number)["source"],
                    fit=source_record(fit), wire_tcp_m=list(wire),
                    states=states, sources=sources, weave_direction=weave)
    if cap_rescan is not None:
        document["cap_rescan"] = cap_rescan
    if p2_from_root is not None:
        document["p2_from_root"] = p2_from_root
    if tip_bias is not None:
        document["tip_bias"] = tip_bias
    if path.exists() and read_report(path) != document:
        revision = sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()[:12]
        path = path.with_stem(f"{path.stem}_{revision}")
    write_report(path, document)
    write_report(scans.target_path(files, number), source_record(path))
    return path


def _physical_design(request):
    spec = read_report(scans.checked_path(request["joint_spec"]))
    model = read_report(scans.checked_path(spec["scene"]["model"]))
    if not isinstance(model.get("pieces"), list):
        raise ValueError("스캔의 시험체 설계 형상을 확인할 수 없습니다.")
    if model.get("id") == DESIGN_ID:
        # The scan planner rebuilds this volume after each placement update.
        # It is excluded from the optical fit and has no physical CAD surface.
        model["pieces"] = [piece for piece in model["pieces"] if piece["id"] != POCKET_ID]
    return model


def _check_scan_setup(reference, request, signature, ignore=()):
    """`ignore`: signature fields that do not matter to the caller (the weld-truth placement does not use the
    corner-touch fit, so a wire length / robot model that differs from the reference scan's is fine)."""
    if (reference.signature.get("model") != signature.get("model")
            and _physical_design(reference.request) == _physical_design(request)):
        signature = dict(signature, model=reference.signature["model"])
    signature = dict(signature, **{key: reference.signature[key] for key in ignore})
    scans._check_scan_setup(reference.signature, signature)


def calculate_root(files, setup, capture, wire):
    record = _config(files, setup, 1)
    reference, fit = require_fit(files, setup, 1, wire)
    current = scans._scan(files, capture)
    if current.request["stage"] != "pre_weld":
        raise ValueError("P1에는 용접 전 스캔이 필요합니다.")
    _require_same_view(files, reference.path, capture)
    anchor = weld_truth_anchor(files, setup, 1, wire)
    _check_scan_setup(reference, current.request, current.signature,
                      ignore=("scanner_wire", "robot") if anchor is not None else ())
    datum = _registered_frame(files, reference, current)
    seam_world = current.world_from_base @ scan_registration(files, current, fit) @ datum
    states = _move_ends(record["states"], {end: seam_world @ scans._matrix(pose) for end, pose in fit["tcp_in_seam"].items()})
    states = _keep_taught_attitude(record["states"], states, wire)
    sources = list(current.sources)
    if anchor is not None:
        return _target_from_truth(files, setup, capture, wire, record, states, sources, anchor)
    bias, truth = weld_tip_bias(files, setup, 1, wire, unbiased_states=states, capture=capture)
    offsets, offset_record = weld_end_offsets(files, 1)
    tip_bias = None
    if truth is not None or offset_record is not None:
        for end, node in NODES.items():
            shift = bias + np.asarray(offsets.get(end, (0., 0., 0.)), float)
            states[node]["position_m"] = (np.asarray(states[node]["position_m"], float) + shift).tolist()
        sources.extend(record for record in (truth, offset_record) if record is not None)
        tip_bias = dict(world_m=bias.tolist(), truth=truth, end_offsets_m=offsets, offsets=offset_record)
    return _target(files, setup, 1, capture, wire, states, sources, None, tip_bias=tip_bias)


WELD_TRUTH_SCHEMA = "construct_robot.hongik_hbeam_weld_truth/1"
MAX_RAW_GROOVE_SHIFT_M = .015     # a larger measured move than this from the truth's scan is refused


ANCHOR_RULE = "raw_seam/2"


def _truth_anchor(files, setup, number, doc, capture_record):
    """World TCPs P1 is placed from, on the truth's scan: a recorded end at the arm's measured TCP; an end not
    recorded at the same place in the groove section as the recorded one - along the RAW-measured seam direction by
    the taught weld length (the taught attitude, so TCP and wire tip move alike)."""
    from construct_robot.application.hbeam_raw_groove import registration

    result = scans.checked_path(capture_record)
    taught = {end: tcp(_config(files, setup, number)["states"][node])[:3, 3] for end, node in NODES.items()}
    travel = taught["goal"] - taught["start"]
    world = scans._scan(files, result).world_from_base[:3, :3]
    direction = world @ np.asarray(registration(result)["seam_direction_S_to_E_base"], float)
    if direction @ travel < 0.:
        direction = -direction
    measured = {end: np.asarray(row["measured"]["position_m"], float) for end, row in doc["ends"].items()}
    tcp_m = dict(measured)
    if "start" not in tcp_m:
        tcp_m["start"] = measured["goal"] - np.linalg.norm(travel) * direction
    if "goal" not in tcp_m:
        tcp_m["goal"] = measured["start"] + np.linalg.norm(travel) * direction
    return dict(rule=ANCHOR_RULE, capture=capture_record, recorded=sorted(measured),
                tcp_m={end: point.tolist() for end, point in tcp_m.items()},
                time=datetime.now().astimezone().isoformat(timespec="seconds"))


def weld_truth_anchor(files, setup, number, wire):
    """Operator 2026-11-28 (the torch hit the column wall at 05:29): with a 1G weld truth, P1 is placed from it and
    the raw points, not from the end estimate. {capture, tcp: {end: World TCP m}, record} or None (no truth for
    the current posture, or not 1G)."""
    if files.joint != "top_flange":
        return None
    path = weld_truth_file(files, number)
    doc = read_report(path)
    if (doc.get("schema") != WELD_TRUTH_SCHEMA or doc.get("posture") != _config(files, setup, number)["source"]
            or not doc.get("ends")):
        return None
    if (doc.get("anchor") or {}).get("rule") != ANCHOR_RULE:
        capture_record = (doc.get("anchor") or {}).get("capture") or next(iter(doc["ends"].values()))["capture"]
        doc["anchor"] = _truth_anchor(files, setup, number, doc, capture_record)
        write_report(path, doc)
    return dict(capture=Path(doc["anchor"]["capture"]["path"]), tcp=doc["anchor"]["tcp_m"], record=source_record(path))


def _target_from_truth(files, setup, capture, wire, record, states, sources, anchor):
    """The truth's TCPs moved by the groove's measured move (raw points, truth scan -> this scan) plus the end
    offsets; the taught attitude. The end estimate is not used."""
    from construct_robot.application import hbeam_raw_groove as raw

    frame = raw.seam_frame(anchor["capture"])
    shifts = raw.groove_shift(anchor["capture"], capture, frame)
    world_from_base = scans._scan(files, capture).world_from_base
    world = world_from_base[:3, :3]
    offsets, offset_record = weld_end_offsets(files, 1)
    origin, u = frame[0], frame[1]
    applied = {}
    for end, node in NODES.items():
        base_tcp = np.linalg.solve(world_from_base, np.r_[np.asarray(anchor["tcp"][end], float), 1.])[:3]
        seam_end = "S" if (base_tcp - origin) @ u < .1 else "E"
        shift = world @ shifts[seam_end]
        if np.linalg.norm(shift) > MAX_RAW_GROOVE_SHIFT_M:
            raise ValueError(f"정답 기록 이후 홈이 {np.linalg.norm(shift) * 1000:.1f} mm 이동했습니다 (원시 점). "
                             "시편을 확인하고 정답을 다시 기록하세요.")
        position = np.asarray(anchor["tcp"][end], float) + shift + np.asarray(offsets.get(end, (0., 0., 0.)), float)
        states[node].update(position_m=position.tolist(),
                            orientation_xyzw=list(record["states"][node]["orientation_xyzw"]))
        applied[end] = dict(seam_end=seam_end, raw_shift_m=shift.tolist())
    sources.extend(item for item in (anchor["record"], offset_record, source_record(anchor["capture"])) if item)
    return _target(files, setup, 1, capture, wire, states, sources, None,
                   tip_bias=dict(mode="weld_truth_raw_groove", truth=anchor["record"], ends=applied,
                                 end_offsets_m=offsets, offsets=offset_record))


def weld_truth_file(files, number):
    return files.work / f"weld_truth_p{number}.json"


def record_weld_truth(files, setup, number, end, measured, wire):
    """Operator 2026-11-28 "지금 자세야 용접할 자세는": the arm stands at the real weld pose of this pass end, in the
    taught attitude. Its wire tip minus the current target's (without a bias already applied) is the scan target's
    tip bias; with both ends recorded, their mean. Returns (bias World m, {end: delta mm})."""
    record = _config(files, setup, number)
    path, target = load_target(files, setup, number, wire)
    node = NODES[end]
    taught, actual = tcp(record["states"][node]), tcp(measured)
    error = scans._attitude_error(taught[:3, :3], actual[:3, :3])
    if error > scans.TOUCH_ANGLE_TOLERANCE_DEG:
        raise ValueError(f"P{number} {LABEL[end]}의 교시 토치 각도와 {error:.2f}° 다릅니다. 교시 자세로 맞춘 뒤 기록하세요.")
    applied_bias = target.get("tip_bias") or {}
    applied = (np.asarray(applied_bias.get("world_m", (0., 0., 0.)), float)
               + np.asarray((applied_bias.get("end_offsets_m") or {}).get(end, (0., 0., 0.)), float))
    predicted = tcp(target["states"][node])
    predicted_tip = predicted[:3, 3] + predicted[:3, :3] @ wire - applied
    measured_tip = actual[:3, 3] + actual[:3, :3] @ wire
    doc = read_report(weld_truth_file(files, number))
    if (doc.get("schema") != WELD_TRUTH_SCHEMA or doc.get("posture") != record["source"]
            or doc.get("wire_tcp_m") != list(wire)):
        doc = dict(schema=WELD_TRUTH_SCHEMA, joint=files.joint, pass_index=number, posture=record["source"],
                   wire_tcp_m=list(wire), ends={})
    doc["ends"][end] = dict(time=datetime.now().astimezone().isoformat(timespec="seconds"), measured=measured,
                            measured_tip_m=measured_tip.tolist(), predicted_tip_m=predicted_tip.tolist(),
                            target=source_record(path), capture=target["capture"],
                            delta_m=(measured_tip - predicted_tip).tolist())
    doc["bias_world_m"] = np.mean([row["delta_m"] for row in doc["ends"].values()], axis=0).tolist()
    # ends recorded on another scan may belong to another specimen position: only this scan's stay
    doc["ends"] = {name: row for name, row in doc["ends"].items() if row["capture"] == target["capture"]}
    doc["bias_world_m"] = np.mean([row["delta_m"] for row in doc["ends"].values()], axis=0).tolist()
    doc.pop("anchor", None)
    if files.joint == "top_flange":
        doc["anchor"] = _truth_anchor(files, setup, number, doc, target["capture"])
    write_report(weld_truth_file(files, number), doc)
    return np.asarray(doc["bias_world_m"]), {name: np.asarray(row["delta_m"]) * 1e3 for name, row in doc["ends"].items()}


WELD_OFFSET_SCHEMA = "construct_robot.hongik_hbeam_weld_end_offset/1"


def weld_offset_file(files, number):
    return files.work / f"weld_end_offset_p{number}.json"


def set_weld_end_offset(files, number, end, offset_world_m, note=""):
    """Operator's fixed World offset of one weld end of this pass, on top of the scan target and its tip bias
    (operator 2026-11-28 "1g goal들 2mm 오른쪽으로" = P1 GOAL World +x 2 mm; 1G P2 follows P1)."""
    if end not in NODES:
        raise ValueError(f"unknown end {end}")
    offset = np.asarray(offset_world_m, float)
    if offset.shape != (3,) or not np.isfinite(offset).all() or np.linalg.norm(offset) > .010:
        raise ValueError("weld end offset must be a finite World vector of at most 10 mm")
    path = weld_offset_file(files, number)
    doc = read_report(path)
    if doc.get("schema") != WELD_OFFSET_SCHEMA:
        doc = dict(schema=WELD_OFFSET_SCHEMA, joint=files.joint, pass_index=number, ends={})
    doc["ends"][end] = dict(world_m=offset.tolist(), note=note,
                            time=datetime.now().astimezone().isoformat(timespec="seconds"))
    write_report(path, doc)
    return path


def weld_end_offsets(files, number):
    """({end: World offset m}, file record) or ({}, None)."""
    path = weld_offset_file(files, number)
    doc = read_report(path)
    if doc.get("schema") != WELD_OFFSET_SCHEMA or not doc.get("ends"):
        return {}, None
    return {end: row["world_m"] for end, row in doc["ends"].items()}, source_record(path)


def weld_tip_bias(files, setup, number, wire, *, unbiased_states=None, capture=None):
    """(bias World m, its file record) of a valid weld truth for this pass, else (zeros, None). A truth recorded with
    another wire length is re-based on the first new target (`unbiased_states` of `capture`): the recorded arm poses
    with the current wire against that target - valid while the specimen has not moved since the record."""
    path = weld_truth_file(files, number)
    doc = read_report(path)
    if (doc.get("schema") != WELD_TRUTH_SCHEMA or doc.get("posture") != _config(files, setup, number)["source"]
            or not doc.get("ends")):
        return np.zeros(3), None
    if doc.get("wire_tcp_m") != list(wire):
        if unbiased_states is None:
            return np.zeros(3), None
        previous = doc.get("wire_tcp_m")
        for end, row in doc["ends"].items():
            actual, predicted = tcp(row["measured"]), tcp(unbiased_states[NODES[end]])
            measured_tip = actual[:3, 3] + actual[:3, :3] @ wire
            predicted_tip = predicted[:3, 3] + predicted[:3, :3] @ wire
            row.update(measured_tip_m=measured_tip.tolist(), predicted_tip_m=predicted_tip.tolist(),
                       capture=source_record(capture) if capture is not None else row.get("capture"),
                       delta_m=(measured_tip - predicted_tip).tolist())
        doc.update(wire_tcp_m=list(wire), rebased=dict(from_wire_tcp_m=previous,
                                                       time=datetime.now().astimezone().isoformat(timespec="seconds")),
                   bias_world_m=np.mean([row["delta_m"] for row in doc["ends"].values()], axis=0).tolist())
        write_report(path, doc)
    return np.asarray(doc["bias_world_m"], float), source_record(path)


def _keep_taught_attitude(taught, states, wire):
    """Operator 2026-11-28 "지금 자세야 용접할 자세는": the taught torch attitude is the weld attitude. The scan and
    touch registration only move the wire tip; its rotation (the scan frame's roll, ±2-3 deg between scans of one
    specimen) is not applied - it swung the bracket into the column at the 1G START."""
    out = deepcopy(states)
    for node in NODES.values():
        moved, kept = tcp(states[node]), tcp(taught[node])
        tip = moved[:3, 3] + moved[:3, :3] @ wire
        out[node].update(position_m=(tip - kept[:3, :3] @ wire).tolist(),
                         orientation_xyzw=matrix_quat(kept[:3, :3]).tolist())
    return out


def load_target(files, setup, number, wire, *, skip_rescan_correction=None):
    record = _config(files, setup, number)
    receipt = read_report(scans.target_path(files, number))
    if not receipt:
        raise ValueError(f"{scans.POSITIONS[files.joint]} P{number}의 개발 스캔 단계부터 실행하세요.")
    path = scans.checked_path(receipt)
    doc = read_report(path)
    from_root = doc.get("p2_from_root")
    if number == 2 and skip_rescan_correction is not None and bool(from_root) != skip_rescan_correction:
        raise ValueError("재스캔 보정 사용 설정에 맞춰 P2 계산 단계를 다시 실행하세요.")
    fit = _calibration_file(files, setup, _target_fit_number(files, number, from_root=bool(from_root)), wire)
    if (doc.get("geometry_rule") != GEOMETRY_RULES[files.joint] or doc.get("joint") != files.joint
            or doc.get("pass_index") != number or doc.get("posture") != record["source"]
            or doc.get("reference") != source_record(scans.reference_path(files))
            or read_report(fit).get("root_posture") != _config(files, setup, 1)["source"]
            or doc.get("fit") != source_record(fit) or doc.get("wire_tcp_m") != list(wire)):
        raise ValueError(f"P{number} 교시 또는 보정이 변경되었습니다. 개발 탭에서 목표를 다시 계산하세요.")
    scans.checked_path(doc["capture"])
    for item in doc["sources"]:
        scans.checked_path(item)
    if number == 2:
        root_source = read_report(scans.target_path(files, 1))
        if root_source not in doc["sources"]:
            raise ValueError("루트 스캔이 변경되었습니다. P2 계산 단계를 다시 실행하세요.")
        if from_root or files.joint == "top_flange":
            _, root = load_target(files, setup, 1, wire)
            _, recipe = _relative_p2_layout(files, root["states"], wire)
            if from_root:
                scans.checked_path(from_root["recorded_rescan"])
                if from_root["recipe"] != recipe or doc["capture"] != root["capture"]:
                    raise ValueError("P1 스캔 또는 P2 교시·J 기준이 달라졌습니다. P2를 다시 계산하세요.")
            elif (not _real_root_complete(files, root_source)
                  or (doc.get("cap_rescan") or {}).get("recipe") != recipe):
                raise ValueError("1G P1 완료 기록과 P2 교시·J 기준에 맞는 캡 재스캔이 필요합니다.")
    return path, doc


def _apply_corrected_root(files, setup, wire):
    """Older 3G runs keep their original taught P1 for the Apply snapshot."""
    if files.joint != "web" or not (receipt := read_report(scans.target_path(files, 1))):
        return load_target(files, setup, 1, wire)
    path = scans.checked_path(receipt)
    target = read_report(path)
    if "geometry_rule" in target:
        return load_target(files, setup, 1, wire)
    reference = scans.reference_result(files)
    root_source = _config(files, setup, 1)["source"]
    fit_path = files.work / "root_touch_p1.json"
    fit = read_report(scans.checked_path(target["fit"]))
    if (target.get("joint") != files.joint or target.get("pass_index") != 1
            or target.get("posture") != root_source or target.get("wire_tcp_m") != wire.tolist()
            or target.get("reference") != source_record(scans.reference_path(files))
            or target["fit"] != source_record(fit_path)
            or fit.get("reference") != source_record(reference) or fit.get("posture") != root_source
            or fit.get("root_posture") != root_source or fit.get("wire_tcp_m") != wire.tolist()
            or set(fit.get("ends", {})) != set(NODES) or not fit.get("fit")):
        raise ValueError("저장된 3G P1 스캔과 그때의 교시·보정 기록이 일치해야 합니다.")
    capture = scans._scan(files, scans.checked_path(target["capture"]))
    if capture.request["stage"] != "pre_weld":
        raise ValueError("Apply Corrected P1에는 용접 전 3G 스캔이 필요합니다.")
    scans.checked_path(root_source)
    for source in target["sources"]:
        scans.checked_path(source)
    return path, target


def _relative_p2_layout(files, p1_states, wire):
    root = load_pass_posture_poses(scans.POSITIONS[files.joint], "hbeam_p1")
    cap, cap_source = scans._pass_posture(files, 2)
    groove, groove_source = scans._taught_groove(files.joint)
    j_goal = scans._p2_goal_reference(files.joint)
    states = scans.relative_p2_states(root, p1_states, cap, wire, groove[:3, 0], j_goal)
    return states, dict(root=source_record(root["source"]), cap=cap_source, groove=groove_source, goal_j=j_goal.source)


def require_cap_inputs(files, setup, wire, *, skip_rescan_correction=False):
    require_fit(files, setup, _target_fit_number(files, 2, from_root=skip_rescan_correction), wire)
    if skip_rescan_correction or files.joint == "top_flange":
        _relative_p2_layout(files, _config(files, setup, 1)["states"], wire)


def _p2_weave_direction(record, start):
    weave = record["weave_direction"]
    if weave is None:
        return None
    taught_start = tcp(record["states"][NODES["start"]])
    return (start[:3, :3] @ taught_start[:3, :3].T @ weave).tolist()


def calculate_p2_from_root(files, setup, wire, rescan, *, expected_root):
    """Record the rescan receipt and place P2 using only the active P1 geometry."""
    root_path, root = load_target(files, setup, 1, wire)
    root_source = source_record(root_path)
    if expected_root != root_source:
        raise ValueError("재스캔 중 P1 목표가 변경되었습니다. P2 재스캔을 다시 수집하세요.")
    capture = scans.checked_path(root["capture"])
    recorded, _ = scans._captured(files, rescan)
    before = read_report(capture.parent / "ends/request.json")["captures"]
    after = read_report(recorded.parent / "ends/request.json")["captures"]
    if not after or set(before) & set(after):
        raise ValueError("P2에는 별도로 수집한 왕복 스캔 기록이 필요합니다.")
    cap = _config(files, setup, 2)
    relative_states, recipe = _relative_p2_layout(files, root["states"], wire)
    targets = scans._end_poses(relative_states)
    states = _move_ends(cap["states"], targets)
    sources = [*root["sources"], root_source, *recipe.values()]
    return _target(files, setup, 2, capture, wire, states, sources,
                   _p2_weave_direction(cap, targets["start"]),
                   p2_from_root=dict(recipe=recipe, recorded_rescan=source_record(recorded)))


def plan_scanned_waits(files, target, wire):
    """Plan entry from the groove used to calculate the weld goals."""
    scan = scans._scan(files, scans.checked_path(target["capture"]))
    fit = read_report(scans.checked_path(target["fit"]))["fit"]
    frame = scan.world_from_base @ scan_registration(files, scan, fit)
    if candidate := scan.estimate.get("touch_candidate"):
        frame[:3, 3] += frame[:3, :3] @ candidate["translation_m"]
    planned = deepcopy(target)
    normal = frame[:3, :3] @ scan.basis[:3, 2]
    planned["normal_world"] = normal.tolist()
    if files.joint == "web":
        scans._set_web_root_waits(planned, scan.measured["section_planes"]["top"], frame)
        return _carry_finish(target, planned)
    sections, along, up = groove_sections(scan.measured)
    rotation = frame[:3, :3]
    sections = sections @ rotation.T + frame[:3, 3]
    along, up = rotation @ along, rotation @ up
    for end, state in NODES.items():
        goal = tcp(planned["states"][state])
        wait = wait_above_opening(goal, wire, sections, along, up)
        lift = (wait[:3, 3] - goal[:3, 3]) @ up
        wait[:3, 3] += max(0., OPENING_WAIT_LIFT_M - lift) * up
        planned["states"][WAIT_NODES[end]].update(position_m=wait[:3, 3].tolist(),
                                                  orientation_xyzw=matrix_quat(wait[:3, :3]).tolist())
    planned["cap_approach"] = dict(speed_m_s=ROOT_APPROACH_SPEED_M_S, opening_normal_world=up.tolist())
    return _carry_finish(target, planned)


def _carry_finish(target, planned):
    """The taught weld_finish keeps its place relative to the goal WAIT: it moves with the scanned goal WAIT
    (orientation kept), so the retreat after the weld follows the measured groove (operator 2026-11-28)."""
    name = WAIT_NODES["goal"]
    shift = (np.asarray(planned["states"][name]["position_m"], float)
             - np.asarray(target["states"][name]["position_m"], float))
    finish = planned["states"]["weld_finish"]
    finish.update(position_m=(np.asarray(finish["position_m"], float) + shift).tolist())
    planned["finish_shift_m"] = shift.tolist()
    return planned


def pass_rows(files, setup, number, wire, *, noncontact=False, root_approach=None, skip_rescan_correction=None):
    """The weld stage's rows for one pass: its development target, the scanned WAITs (1G P1: the checked fixture
    approach instead, `root_approach`) and the Build Weld Scenario. Preview and execution both use this.
    Returns (target path, target as executed, rows)."""
    path, target = load_target(files, setup, number, wire, skip_rescan_correction=skip_rescan_correction)
    record = _config(files, setup, number)
    root_pass = files.joint == "top_flange" and number == 1
    if root_pass and root_approach is None:
        raise ValueError("1G P1은 접근 계획(1G P1 접근 계획)이 필요합니다.")
    scan_target = None
    if not root_pass:
        target = scan_target = plan_scanned_waits(files, target, wire)
    rows = program.build_pass(scans.POSITIONS[files.joint], record, target["states"],
                              weave_direction=target["weave_direction"], noncontact=noncontact,
                              root_approach=root_approach if root_pass else None, scan_target=scan_target)
    return path, target, rows


def save_apply_corrected(files):
    """Publish both Apply Corrected poses from one validated development P1."""
    joint = files.joint
    position = scans.POSITIONS[joint]
    development = HBeamFiles(SESSION, joint)
    setup = program.load_program()
    wire = np.asarray(setup["wire_tcp_m"])
    path, target = _apply_corrected_root(development, setup, wire)
    p1_source = source_record(path)
    p1 = {name: target["states"][name] for name in POSTURE_STATES}
    p2, p2_sources = _relative_p2_layout(files, p1, wire)
    approach = read_report(root_approach_path(path)) if joint == "top_flange" else {}
    start_blocked = (approach.get("target") == p1_source
                     and "blocked_at" in approach.get("routes", {}).get("start", {}))
    registration = "저장된 P1 보정"
    if target.get("geometry_rule"):
        landmark = "윗모서리" if position == "1G" else LANDMARK_LABELS[position]
        registration = f"{landmark} 정합"
    report = dict(schema=APPLY_CORRECTED_SCHEMA, session=str(files.session.resolve()), joint=joint,
                  registration=registration,
                  previous_scan=read_report(scans.target_path(files, 1)),
                  development_p1=p1_source, wire_tcp_m=wire.tolist(),
                  sources=[*target["sources"], target["fit"], target["reference"], *p2_sources.values()],
                  passes={"1": dict(states=p1, start_blocked=start_blocked),
                          "2": dict(states=p2, schema=scans.P2_FROM_P1_SCHEMA, p2_goal_reference=p2_sources["goal_j"])})
    output = development.work / "apply_corrected.json"
    write_report(output, report)
    return output


def load_apply_corrected(files, number):
    development = HBeamFiles(SESSION, files.joint)
    output = development.work / "apply_corrected.json"
    export = read_report(output)
    if export.get("session") != str(files.session.resolve()):
        return None
    if (export.get("schema") != APPLY_CORRECTED_SCHEMA
            or export.get("joint", files.joint) != files.joint):
        raise ValueError("저장된 H형강 보정 목표를 확인하세요.")
    root_source = read_report(scans.target_path(development, 1))
    if number == 2:
        receipt = read_report(scans.target_path(development, 2))
        # 3G's archived rescan targets retain their separate Apply workflow.
        from_root = bool(receipt and read_report(Path(receipt["path"])).get("p2_from_root"))
        if receipt and (files.joint == "top_flange" or from_root):
            setup = program.load_program()
            path, target = load_target(development, setup, 2, np.asarray(setup["wire_tcp_m"]))
            states = {name: target["states"][name] for name in POSTURE_STATES}
            registration = "P1 스캔으로 계산 · 재스캔은 기록용" if from_root else "P1 후 재스캔 비드 보정"
            if from_root:
                target = dict(target, schema=scans.P2_FROM_P1_SCHEMA)
            return path, dict(target, states=states, registration=registration, capture_run=path.parent.name)
        if files.joint == "top_flange" and _real_root_complete(development, root_source):
            raise ValueError("1G P1 후 재스캔으로 비드 양끝을 계산한 뒤 P2를 불러오세요.")
    if export.get("previous_scan") != read_report(scans.target_path(files, 1)):
        return None
    if export.get("development_p1") != root_source:
        raise ValueError("개발 P1 스캔 또는 보정이 바뀌었습니다. Apply Corrected 목표를 다시 저장하세요.")
    path = scans.checked_path(export["development_p1"])
    for source in export["sources"]:
        scans.checked_path(source)
    target = export["passes"][str(number)]
    if set(target["states"]) != set(POSTURE_STATES):
        raise ValueError("저장된 H형강 보정 목표의 교시 자세 목록이 올바르지 않습니다.")
    return output, dict(target, wire_tcp_m=export["wire_tcp_m"], capture_run=path.parent.name,
                        registration=export.get("registration", "윗모서리 정합"))


def root_approach_path(target, noncontact=False):
    mode = "clearance_approach" if noncontact else "root_approach"
    return target.with_name(f"{target.stem}_{mode}.json")


def calculate_root_approach(files, setup, path, target, wire, *, noncontact=False):
    from construct_robot.application.hongik_hbeam_root_approach import plan

    _, fit = require_fit(files, setup, 1, wire)
    capture = scans._scan(files, scans.checked_path(target["capture"]))
    robot_path = capture.path.parent / "robot/robot_description.urdf"
    lift = _config(files, setup, 1)["scenario"]["safe_approach_mm"] * .001 if noncontact else 0.
    fit = dict(fit, base_from_scan=scan_registration(files, capture, fit).tolist())
    report = plan(capture, fit, target["states"], wire, robot_path.read_text(), lift_m=lift, noncontact=noncontact)
    report.update(target=source_record(path), robot_sha256=capture.robot_sha256)
    output = root_approach_path(path, noncontact)
    write_report(output, report)
    return output


def load_root_approach(path, robot, *, noncontact=False):
    from construct_robot.application.hongik_hbeam_root_approach import SCHEMA

    report = read_report(root_approach_path(path, noncontact))
    if (report.get("schema") != SCHEMA or report.get("target") != source_record(path)
            or report.get("noncontact") is not noncontact
            or report.get("robot_sha256") != sha256(robot.encode()).hexdigest()):
        raise ValueError("최신 P1 스캔·보정과 현재 로봇 모델로 접근 경로를 다시 계산하세요.")
    return report


def pose_comparison(setup):
    wire = np.asarray(setup["wire_tcp_m"])
    passes, sections = [], {}
    for position, joint in program.JOINTS.items():
        files = HBeamFiles(SESSION, joint)
        for number in (1, 2):
            taught = _config(files, setup, number)["states"]
            try:
                path, target = load_target(files, setup, number, wire)
            except (OSError, ValueError, KeyError, TypeError):
                passes.append((position, number, taught, None, None))
                continue
            passes.append((position, number, taught, target["states"], path.parent.name))
            if number != 1:
                continue
            try:
                captured = scans._scan(files, scans.checked_path(target["capture"]))
                _, fit = require_fit(files, setup, number, wire)
                shape, _, _ = groove_sections(captured.measured)
                if candidate := captured.estimate.get("touch_candidate"):
                    shape += candidate["translation_m"]
                frame = captured.world_from_base @ scan_registration(files, captured, fit)
                sections[position] = shape @ frame[:3, :3].T + frame[:3, 3]
            except (OSError, ValueError, KeyError, TypeError):
                continue
    return passes, sections, wire


def root_done(files, target, fake_arc):
    write_report(files.work / "root_complete.json", dict(target=source_record(target), fake_arc=bool(fake_arc)))


def invalidate_cap(files):
    (files.work / "root_complete.json").unlink(missing_ok=True)
    scans.invalidate_target(files, 2)


def _real_root_complete(files, root_source):
    return bool(root_source) and read_report(files.work / "root_complete.json") == dict(
        target=root_source, fake_arc=False)


def root_baseline(files, setup, wire, *, require_weld=True):
    path, target = load_target(files, setup, 1, wire)
    if require_weld and not _real_root_complete(files, source_record(path)):
        raise ValueError("캡 재스캔에는 이 개발 시퀀스의 실제 루트 용접 완료 기록이 필요합니다.")
    return path, scans._scan(files, scans.checked_path(target["capture"]))


def _cap_probe_offset(measured, tip):
    """Use the opening centre to observe height at the taught station."""
    ends = np.asarray([measured["ends"][end]["point_m"] for end in ("S", "E")])
    frame = scans._groove_frame(ends, measured["centerline"]["n"])
    along, across, normal = frame[:3, :3].T
    origin = frame[:3, 3]
    planes = measured["section_planes"]
    lip = origin + ((tip - origin) @ along) * along
    top = planes["top"]
    top_projection = normal @ top["N"]
    walls = (planes["square"], planes["bevel"])
    wall_normals = np.asarray([wall["N"] for wall in walls])
    wall_projections = wall_normals @ across
    if abs(top_projection) < 1e-6 or np.any(abs(wall_projections) < 1e-6):
        raise ValueError("P2 비드 높이를 측정할 개구부 방향을 확인할 수 없습니다.")
    lip += normal * ((top["c"] - lip @ top["N"]) / top_projection)
    opening = (np.asarray([wall["c"] for wall in walls]) - wall_normals @ lip) / wall_projections
    if not np.isfinite(opening).all() or abs(opening[1] - opening[0]) <= 0.001:
        raise ValueError("P2 비드 높이를 측정할 개구부를 확인할 수 없습니다.")
    return (np.mean(opening) - (tip - lip) @ across) * across


def prepare_cap(files, setup, capture, wire):
    """Freeze the P2 teaching in the actual pre-root scan's sensor coordinates."""
    root_target, before = root_baseline(files, setup, wire)
    fit_number = _target_fit_number(files, 2)
    reference, fit = require_fit(files, setup, fit_number, wire)
    _check_scan_setup(reference, before.request, before.signature)
    datum = _registered_frame(files, reference, before)
    request_path = capture.parent / "ends/request.json"
    request = read_report(request_path)
    robot = ET.parse(capture.parent / "robot/robot_description.urdf").getroot()
    _check_scan_setup(before, request, scans._request_signature(request, robot))
    if set(request["captures"]) & set(before.request["captures"]):
        raise ValueError("캡에는 새 왕복 스캔이 필요합니다.")
    _require_same_view(files, before.path, capture)
    measured = deepcopy(before.measured)
    measured["endpoints_ready"] = True
    if candidate := before.estimate.get("touch_candidate"):
        shift = np.asarray(candidate["translation_m"], float)
        for end in measured["ends"].values():
            normal = np.asarray(end["boundary_normal"])
            axis = np.asarray(measured["centerline"].get("station_axis", normal))
            end.update(point_m=(np.asarray(end["point_m"]) + shift).tolist(),
                       s_m=end["s_m"] + float(axis @ shift),
                       boundary_offset_m=end["boundary_offset_m"] + float(normal @ shift))
    scanner_wire = scans._scanner_wire(request)
    probe_offsets = {}
    recipe = None
    if files.joint == "top_flange":
        states, recipe = _relative_p2_layout(files, read_report(root_target)["states"], wire)
        frame = before.world_from_base @ scans._matrix(fit["base_from_scan"])
        poses = {end: np.linalg.solve(frame, pose) for end, pose in scans._end_poses(states).items()}
    else:
        poses = {end: datum @ scans._matrix(pose) for end, pose in fit["tcp_in_seam"].items()}
    row = dict(pass_index=2, tcp_frame=request["tcp_frame"],
               current_wire_reference=dict(tcp_from_wire_mm=request["tcp_from_wire_mm"]))
    for end, pose in poses.items():
        tip = pose[:3, 3] + pose[:3, :3] @ wire
        offset = _cap_probe_offset(measured, tip)
        probe_offsets[end] = offset.tolist()
        pose[:3, 3] = (pose[:3, 3] + pose[:3, :3] @ (wire - scanner_wire) + offset) * 1e3
        row[f"{end}_tcp_pose_base_mm"] = pose.tolist()
    frozen = capture.parent / "development_baseline"
    section = scans._save(frozen / "measured_joint.json", measured)
    completed = dict(pass_index=1, tcp_frame=row["tcp_frame"], current_wire_reference=row["current_wire_reference"])
    previous = scans._save(frozen / "programme.json", dict(frame=request["base_frame"], request=before.request,
                           measured_joint_file=str(section), completed_pass_index=0, passes=[completed, row],
                           probe_offsets_base_m=probe_offsets))
    spec = read_report(scans.checked_path(request["joint_spec"]))["rough"]
    sigmas = np.asarray([spec[f"sigma_{axis}_m"] for axis in ("along", "across", "normal")])
    scans._save(request_path, dict(request, stage="post_weld", completed_pass_index=1, previous=str(previous),
                rescan_surface_options=dict(mode=CAP_MODE),
                rescan_placement_prior=dict(translation_sigma_m=np.sqrt((datum[:3, :3] ** 2) @ sigmas ** 2).tolist(),
                                            rotation_sigma_rad=spec["tilt_sigma_rad"], source="pre-root H-beam design")))
    return dict(root=source_record(root_target), previous=source_record(previous), section=source_record(section),
                fit=source_record(_calibration_file(files, setup, fit_number, wire)), before=before.sources[0],
                recipe=recipe)


def compare_cap_surface(capture):
    """Check whether the apparent filled band was already present before P1."""
    from scan_l0.joint_rescan import SurfaceOptions, surface_observation
    from scan_l0.kiro_joint_delivery import inputs, previous_measurement
    from scan_l0.measured_joint import observation

    ends = capture.parent / "ends"
    estimate_path = ends / "end_estimate.json"
    estimate = read_report(estimate_path)
    request = read_report(ends / "request.json")
    previous = scans.checked_path(estimate["rescan_correction"]["reference_estimate"])
    baseline = read_report(previous)
    measured, _ = previous_measurement(previous)
    surface_options = dict(estimate["rescan_correction"]["surface_options"])
    surface_options.pop("mode", None)
    options = SurfaceOptions(**surface_options)
    legs, _, _, _, sensor, _ = inputs(baseline["request"])
    points, rows = surface_observation(observation(legs, sensor), measured, options)
    floor_noise = next(surface["residual_p90_m"] for surface in measured["surfaces"] if surface["role"] == "floor")
    if not np.isfinite(floor_noise) or floor_noise < 0.:
        raise ValueError("용접 전 스캔에서 홈 바닥 측정 잔차를 확인할 수 없습니다.")
    before = next(row for row in baseline["passes"] if row["pass_index"] == 2)
    after = next(row for row in estimate["passes"] if row["pass_index"] == 2)["rescan_correction"]["ends"]
    wire = scans._scanner_wire(request)
    comparison = {}
    for end in NODES:
        pose = scans._pose_mm(before[f"{end}_tcp_pose_base_mm"])
        aim = pose[:3, 3] + pose[:3, :3] @ wire
        try:
            pre = cap_landing(points, rows, measured, aim, options)
        except ValueError:
            comparison[end] = dict(before_height_m=None, bead_supported=True)
        else:
            change = after[end]["surface_height_m"] - pre["surface_height_m"]
            comparison[end] = dict(before_height_m=pre["surface_height_m"], height_increase_m=change,
                                   bead_supported=bool(np.isfinite(change) and change > floor_noise))
    report = ends / CAP_SURFACE_COMPARISON
    write_report(report, dict(estimate=source_record(estimate_path), reference=source_record(previous),
                              floor_residual_p90_m=floor_noise, ends=comparison))
    return report


def calculate_cap(files, setup, capture, wire, inputs):
    record = _config(files, setup, 2)
    fit_number = _target_fit_number(files, 2)
    _, fit = require_fit(files, setup, fit_number, wire)
    root, before = root_baseline(files, setup, wire)
    current = scans._scan(files, capture)
    _check_scan_setup(before, current.request, current.signature)
    doc = current.estimate
    registration = doc.get("rescan_correction") or {}
    if (not registration.get("applied") or registration.get("reference_estimate") != inputs["previous"]
            or inputs["root"] != source_record(root) or inputs["before"] != before.sources[0]
            or inputs["fit"] != source_record(_calibration_file(files, setup, fit_number, wire))):
        raise ValueError("루트 스캔과 캡 재스캔의 등록 근거가 일치하지 않습니다.")
    row = next((row for row in doc["passes"] if row["pass_index"] == 2), None)
    observation = (row.get("rescan_correction") or {}).get("ends", {}) if row else {}
    if any(observation.get(end, {}).get("method") != CAP_MODE
           or observation[end].get("lateral_shift_m") != 0. for end in NODES):
        raise ValueError("P2 시작·끝에서 채워진 비드의 높이를 관측해야 합니다.")
    baseline = read_report(scans.checked_path(inputs["previous"]))
    registration = scans._pose_mm(doc["rescan_registration"]["D_base_mm"])
    frame = current.world_from_base @ scans._matrix(fit["base_from_scan"])
    scanner_wire = scans._scanner_wire(current.request)
    targets = {}
    for end in NODES:
        pose = scans._pose_mm(row[f"{end}_tcp_pose_base_mm"])
        offset = registration[:3, :3] @ baseline["probe_offsets_base_m"][end]
        pose[:3, 3] += pose[:3, :3] @ (scanner_wire - wire) - offset
        targets[end] = frame @ pose
    states = _move_ends(record["states"], targets)
    sources = [*current.sources, inputs["before"], inputs["root"], inputs["previous"], inputs["section"]]
    cap_rescan = None
    if files.joint == "top_flange":
        if any(not np.isfinite(observation[end].get("height_change_m", np.nan)) for end in NODES):
            raise ValueError("P2 시작·끝의 비드 높이 보정값이 유효하지 않습니다.")
        compared = capture.parent / "ends" / CAP_SURFACE_COMPARISON
        comparison = read_report(compared)
        if (comparison.get("reference") != inputs["previous"]
                or comparison.get("estimate") != source_record(capture.parent / "ends/end_estimate.json")):
            raise ValueError("P2 비드를 용접 전 스캔과 비교한 기록이 필요합니다.")
        for end in NODES:
            if not comparison["ends"][end]["bead_supported"]:
                increase = comparison["ends"][end]["height_increase_m"] * 1000.
                raise ValueError(f"1G P2 {LABEL[end]} · 용접 전과 비드 높이 차이 {increase:+.2f} mm · 기존 표면과 구별되지 않습니다.")
        _, recipe = _relative_p2_layout(files, read_report(root)["states"], wire)
        if recipe != inputs["recipe"]:
            raise ValueError("1G P2 교시 또는 J가 재스캔 중 변경되었습니다. 다시 계산하세요.")
        sources.extend([source_record(compared), *recipe.values()])
        cap_rescan = dict(recipe=recipe, ends=observation)
        weave = _p2_weave_direction(record, targets["start"])
    else:
        transfer = frame @ registration @ _registration_frame(files, before)
        weave = (transfer[:3, :3] @ fit["weave_in_seam"]).tolist() if fit["weave_in_seam"] is not None else None
    return _target(files, setup, 2, capture, wire, states,
                   sources, weave, cap_rescan=cap_rescan)


def main():
    import argparse
    import os

    os.environ.setdefault("HONGIK_HBEAM_SITE", str(Path(os.environ["HONGIK_FS_PREFIX"]) / "kiro_site/site.yaml"))
    from hongik_scan_ros import lab_hbeam

    parser = argparse.ArgumentParser(description="Hongik H-beam development file operations")
    parser.add_argument("joint", choices=sorted(program.JOINTS.values()))
    actions = parser.add_subparsers(dest="command", required=True)
    fit = actions.add_parser("fit")
    fit.add_argument("number", choices=(1, 2), type=int)
    actions.add_parser("rebind")
    estimate = actions.add_parser("estimate")
    estimate.add_argument("capture", type=Path)
    approach = actions.add_parser("approach")
    approach.add_argument("target", type=Path)
    approach.add_argument("--noncontact", action="store_true")
    scan = actions.add_parser("scan")
    scan.add_argument("placement", type=Path)
    scan.add_argument("view", type=Path)
    scan.add_argument("--mode", choices=("real", "simulation"), required=True)
    scan.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    files = HBeamFiles(SESSION, args.joint)
    if args.command == "scan":
        return _run_scan_cli(lab_hbeam, files, args)
    if args.command == "fit":
        setup = program.load_program()
        wire = np.asarray(setup["wire_tcp_m"])
        metrics = fit_touch(files, setup, args.number, wire)
        label = "3G P1·P2 공통" if calibration_pass(files, setup, 2, wire) == 1 else f"P{args.number}"
        print(f"{label} 2점 보정 완료 · 잔차 {max(metrics['left_at_points_mm']):.2f} mm", flush=True)
        return 0
    if args.command == "rebind":
        setup = program.load_program()
        wire = np.asarray(setup["wire_tcp_m"])
        done = []
        for number in sorted({calibration_pass(files, setup, number, wire) for number in (1, 2)}):
            metrics = rebind_touch(files, setup, number, wire)
            if metrics is not None:
                done.append(f"P{number} 잔차 {max(metrics['left_at_points_mm']):.2f} mm")
        print(f"모서리 터치 새 기준·와이어 {wire[2] * 1000:g} mm로 다시 보정 · " + (" / ".join(done) or "기록 없음"),
              flush=True)
        return 0
    if args.command == "approach":
        if files.joint != "top_flange":
            raise ValueError("보정 형상 접근 계획은 1G P1 전용입니다.")
        setup = program.load_program()
        wire = np.asarray(setup["wire_tcp_m"])
        path, target = load_target(files, setup, 1, wire)
        if path != args.target.resolve():
            raise ValueError("선택한 P1 목표가 바뀌었습니다. 접근 경로를 다시 요청하세요.")
        output = calculate_root_approach(files, setup, path, target, wire, noncontact=args.noncontact)
        print(f"1G P1 보정 형상 접근 계산 · {output}", flush=True)
        return 0
    capture, _ = scans._captured(files, args.capture)
    if files.joint == "web":
        os.environ["CONSTRUCT_HBEAM_WEB_FLOOR_RECOVERY"] = "1"
    request = lab_hbeam.build_parser().parse_args([
        "estimate", "--result", str(capture), "--cell-reference", str(files.reference),
        "--r5-python", os.environ["R5_PYTHON"], "--r5-root", os.environ["HONGIK_FS_SOURCE_ROOT"],
    ])
    rc = lab_hbeam.cmd_estimate(request)
    if rc == 0 and files.joint == "top_flange":
        estimate_request = read_report(capture.parent / "ends/request.json")
        if estimate_request.get("stage") == "post_weld":
            compare_cap_surface(capture)
    return rc


def _require_live_wire(robot, wire, tolerance):
    tcp_frame = "right_manipulator_ee_point"
    link = "hongik_welding_wire_link"
    collision = robot.find(f"link[@name='{link}']/collision")
    cylinder = collision.find("geometry/cylinder") if collision is not None else None
    origin = collision.find("origin") if collision is not None else None
    if cylinder is None or origin is None:
        raise ValueError("실행 중인 로봇 모델에서 H형강 와이어 충돌 형상을 찾을 수 없습니다.")
    length = float(cylinder.attrib["length"])
    mount = fixed_transform(robot, tcp_frame, link)
    centre = mount[:3, 3] + mount[:3, :3] @ np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
    half_wire = mount[:3, 2] * length / 2.
    ends = (centre - half_wire, centre + half_wire)
    tips = [fixed_transform(robot, tcp_frame, name)[:3, 3] for name in ("hongik_wire_tip", "hongik_weld_link")]
    if (not np.isfinite(length) or length <= 0.
            or not np.allclose(np.fromstring(origin.get("rpy", "0 0 0"), sep=" "), 0.)
            or np.linalg.norm(ends[0]) > tolerance
            or any(np.linalg.norm(point - wire) > tolerance for point in [ends[1], *tips])):
        raise ValueError(f"실행 중인 와이어 충돌 모델 {length * 1000:g} mm · Connection 탭 와이어 {wire[2] * 1000:g} mm. "
                         "Connection 탭 길이를 바꿨으면 GUI를 다시 시작하세요 (런치가 그 길이로 와이어 모델을 띄웁니다).")


def _development_scan_platform(lab, shared, files, platform, wire):
    """Materialize the development wire and its scan programme in the development session."""
    tcp_frame = lab._params(platform)["kiro"]["tcp_frame"]
    length = float(wire[2]) * 1000.
    wire_doc = dict(format_version=1, frame=tcp_frame, tip_tcp_m=wire.tolist(),
                    wire_direction_tcp=[0., 0., 1.], stickout_mm_at_calibration=length, stickout_mm=length,
                    method="Nominal 14번 H형강 개발 와이어", computed="hongik_hbeam_development")
    return shared.scan_platform_with_wire(lab, platform, files.work, files.joint, wire_doc)


def _run_scan_cli(lab, files, args):
    import fcntl
    import os
    import hbeam_pipeline as shared

    # The installed server is a shared cell resource. Use its existing lock
    # and return its reference file to the state found on entry.
    for path in (args.placement, args.view):
        if path.resolve(strict=True).parent != files.work.resolve():
            raise ValueError("개발 작업 폴더의 레이저 입력이 필요합니다.")
    prefix = Path(os.environ["HONGIK_FS_PREFIX"])
    site = Path(os.environ.get("HONGIK_HBEAM_SITE", prefix / "kiro_site/site.yaml"))
    site_files = lab.site_files(site)
    cfg = lab._params(site_files["platform_config"])
    wire = np.asarray(program.load_program()["wire_tcp_m"], dtype=float)
    tolerance = float(cfg["moveit_jtc"]["path_check_tol_m"])
    scan_platform = shared.scan_platform_config(Path(site_files["platform_config"]).resolve())
    platform = _development_scan_platform(lab, shared, files, scan_platform, wire)
    setup = site_files["setup"]
    if files.joint == "top_flange":
        setup, site_files["design_model"] = shared.top_flange_setup(setup, site.parent)
    argv = ["--joint", files.joint, "--global-input", str(args.placement), "--view-of", str(args.view),
            "--platform-config", str(platform), "--setup", str(setup), "--calib-file", str(site_files["calib_file"]),
            "--cell-reference", str(files.reference), "--out-root", str(files.work / "runs"),
            "--expected-mode", args.mode, "--capture-only", "--confirm", "once",
            "--acquisition-root", os.environ.get("HONGIK_HBEAM_ACQUISITION", str(prefix / "sessions/acquisitions")),
            "--r5-python", os.environ["R5_PYTHON"], "--r5-root", os.environ["HONGIK_FS_SOURCE_ROOT"]]
    if not args.execute:
        argv += ["--dry-run"]
    view = read_report(args.view)["scan_view"]
    if files.joint == "top_flange" and "pitch_deg" in view:
        pitch = float(view["pitch_deg"])
        argv += [f"--leg-pitch-deg={pitch:g} {pitch:g}"]
    distance = shared.scan_standoff_mm(view.get("standoff_mm"), args.placement, cfg["sensor"]["z_valid_mm"])
    if distance is not None:
        argv += ["--standoff-mm", str(distance)]
    parsed = lab.build_parser().parse_args(["run", *argv])
    reference = site.parent / f"cell_reference_domain_{os.environ['ROS_DOMAIN_ID']}.yaml"
    with reference.with_suffix(".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("다른 H형강 작업이 스캔 서버를 사용하고 있습니다.") from None
        previous = reference.read_bytes() if reference.exists() else None
        try:
            return shared.run_checked_scan(lab, parsed, argv, site_files, cfg, reference,
                                           check_robot=lambda robot: _require_live_wire(robot, wire, tolerance))
        finally:
            if previous is None:
                reference.unlink(missing_ok=True)
            else:
                shared.write_file(reference, previous)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(f"홍익 H형강 개발 · {error}", flush=True)
        raise SystemExit(2)
