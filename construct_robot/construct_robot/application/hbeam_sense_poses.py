"""H-beam top-flange (1G) scan teach poses from the placement (operator 2026-11-23).

The Hongik teach (keys i / s / e) needs the laser line across the groove near each end. With the measured placement the
laser targets are known: the groove opening 25 mm inside each end. The scanner keeps the attitude of the operator's
reference teach (the 23:49 one looked along the groove from the robot side, about 30 deg below horizontal - a straight
down view has no collision-free solution in this cell) and is only moved so that its optical axis hits the target at a
standoff inside the sensor window (233 .. 544 mm). Pure geometry; the GUI solves IK, confirms and moves.
"""

from datetime import datetime
from hashlib import sha256
from math import degrees
from pathlib import Path

import numpy as np
import yaml

from construct_robot.application.hbeam_sensing import HBeamFiles
from construct_robot.application.hbeam_sequence import nearest_joint_angle
from construct_robot.io.teaching_yaml import ARM_JOINT_NAMES, _finite_float, atomic_yaml, teaching_config_dir

# model frame (hongik_hbeam_link = the design model): the top-flange groove
ROOT_X_M = 0.2128166             # root line x
OPENING_OFFSET_X_M = 0.012       # aim at the opening (bevel side of the root line)
TOP_Z_M = 1.016                  # flange top
END_Y_M = {"s": 0.300, "e": 0.500}
INSIDE_M = 0.025                 # target this far inside each end
STANDOFFS_M = {"s": (0.36, 0.33, 0.40, 0.30), "e": (0.40, 0.36, 0.44, 0.33)}
SENSOR_WINDOW_M = (0.233, 0.544)
SCAN_TEACH_JOINTS = {"1G": "top_flange", "3G": "web"}
SCAN_POSTURE_ROLES = ("reference", "start", "end")
SCAN_POSTURES_SCHEMA = "construct_robot.hbeam_scan_postures/1"
SCAN_TEACH_STATUS = "hbeam_scan_teaching=v1"


def scan_postures_path(position):
    if position not in SCAN_TEACH_JOINTS:
        raise ValueError(f"Unsupported H-beam position: {position}")
    return teaching_config_dir() / f"hbeam_scan_postures_{position.lower()}.yaml"


def _joint_state(names, positions):
    names = tuple(names)
    positions = tuple(_finite_float(value, "Joint angle") for value in positions)
    if len(names) != 6 or set(names) != ARM_JOINT_NAMES["right"] or len(positions) != 6:
        raise ValueError("A finite six-joint right-arm posture is required")
    values = dict(zip(names, positions))
    order = sorted(values)
    return {"names": order, "positions_rad": [values[name] for name in order]}


def _posture_version(row, placement_time):
    recorded = datetime.fromisoformat(row["recorded"]).astimezone()
    moved = row.get("moved_with_placement") or placement_time
    return (max(recorded, datetime.fromisoformat(moved).astimezone()) if moved else recorded, recorded)


def save_scan_postures(folder, position, *, newest_only=False):
    """Store the latest complete teach as a named scan preset, with its source identity."""
    path = scan_postures_path(position)
    files = HBeamFiles(Path(folder).expanduser().resolve(), SCAN_TEACH_JOINTS[position])
    teach_data, reference_data = files.teach.read_bytes(), files.reference.read_bytes()
    teach, reference = yaml.safe_load(teach_data), yaml.safe_load(reference_data)
    teach_hash, ref_hash = sha256(teach_data).hexdigest(), sha256(reference_data).hexdigest()
    try:
        if teach["position"] != position:
            raise ValueError(f"Expected {position} teach, got {teach['position']}")
        if teach["reference_posture"]["sha256"] != ref_hash:
            raise ValueError("The reference posture and laser teach are from different saves")
        poses = {"reference": {"recorded": str(reference["time"]), "joint_state":
                               _joint_state(reference["joint_names"], reference["joints_rad"])}}
        for role in ("start", "end"):
            entry = teach[role]
            joints = entry["joint_state"]
            poses[role] = {"recorded": str(entry["time"]), "point_source": str(entry["point_source"]),
                           "joint_state": _joint_state(joints["joint_names"], joints["joints_rad"])}
        moved = teach.get("moved_with_placement") or {}
        if moved.get("time"):
            for role in SCAN_POSTURE_ROLES:
                poses[role]["moved_with_placement"] = moved["time"]
        doc = {
            "schema": SCAN_POSTURES_SCHEMA, "welding_position": position, "session_joint": files.joint,
            "saved": datetime.now().astimezone().isoformat(timespec="seconds"), "teach_time": str(teach["time"]),
            "plate_normal_measured": teach["plate_normal"]["measured"] is True,
            "sources": {"teach": {"path": str(files.teach), "sha256": teach_hash},
                        "cell_reference": {"path": str(files.reference), "sha256": ref_hash}},
            "poses": poses,
        }
    except (KeyError, TypeError) as error:
        raise ValueError(f"Incomplete {position} scan teach: {files.work}") from error
    if newest_only and path.is_file():
        saved = yaml.safe_load(path.read_text(encoding="utf-8"))
        if (saved.get("schema") != SCAN_POSTURES_SCHEMA or saved.get("welding_position") != position
                or saved.get("session_joint") != files.joint):
            raise ValueError(f"Unexpected scan posture type in {path.name}")
        saved_poses = saved["poses"]
        saved_placement = (saved.get("moved_with_placement") or {}).get("time")
        for role, row in poses.items():
            old = saved_poses.get(role)
            if old is None:
                continue
            if _posture_version(row, None) <= _posture_version(old, saved_placement):
                poses[role] = old
                continue
            before, state = old["joint_state"], row["joint_state"]
            previous = dict(zip(before["names"], before["positions_rad"], strict=True))
            state["positions_rad"] = [nearest_joint_angle(q, previous[name])
                                      for name, q in zip(state["names"], state["positions_rad"], strict=True)]
        if poses == saved_poses:
            return path
    if moved:
        doc["moved_with_placement"] = moved
    atomic_yaml(path, doc)
    return path


def _scan_postures_snapshot(position):
    path = scan_postures_path(position)
    contents = path.read_bytes()
    doc = yaml.safe_load(contents)
    try:
        if (doc["schema"] != SCAN_POSTURES_SCHEMA or doc["welding_position"] != position
                or doc["session_joint"] != SCAN_TEACH_JOINTS[position] or not isinstance(doc["teach_time"], str)):
            raise ValueError(f"Unexpected scan posture type in {path.name}")
        for role in SCAN_POSTURE_ROLES:
            row = doc["poses"][role]
            state = row["joint_state"]
            row["joint_state"] = _joint_state(state["names"], state["positions_rad"])
    except (KeyError, TypeError) as error:
        raise ValueError(f"Incomplete scan posture file: {path.name}") from error
    return path, contents, doc


def load_scan_postures(position):
    return _scan_postures_snapshot(position)[2]


def scan_teaching_applies(args):
    """The ordinary 3G pre-weld scan uses the operator's saved scan postures."""
    return args.joint == "web" and not any(getattr(args, name, None) for name in
                                           ("p1_baseline", "completed_pass", "view_of", "arm_configuration"))


def scan_teaching_reference(placement, robot, eoat_frame):
    """Build a scan-specific posture and view from the 3G preset and current placed seam."""
    from scan_core.fk_urdf import chain_from_joints, parse_urdf_joints_root
    from scan_l0.arm_configuration import arm_branch, configuration_key, wrist_family

    path, contents, saved = _scan_postures_snapshot("3G")
    chain = chain_from_joints(parse_urdf_joints_root(robot), placement["frame"], eoat_frame)
    names = list(chain.joint_names)
    points = placement["reference_points_m"]
    axis = np.asarray(points["b"], dtype=float) - np.asarray(points["a"], dtype=float)
    length = float(np.linalg.norm(axis))
    if axis.shape != (3,) or not np.isfinite(length) or length <= 1e-9:
        raise ValueError("3G 기준 형강의 S/E 방향을 계산할 수 없습니다.")
    axis /= length

    poses, branches, wrists, frames = {}, {}, {}, {}
    for role in SCAN_POSTURE_ROLES:
        state = saved["poses"][role]["joint_state"]
        joints = dict(zip(state["names"], state["positions_rad"]))
        q = np.asarray([joints[name] for name in names], dtype=float)
        problems = chain.limit_problems(q)
        if problems:
            raise ValueError(f"3G 저장 {role} 자세가 관절 한계를 벗어났습니다 · {'; '.join(problems)}")
        poses[role] = {"joints_rad": q.tolist(), "recorded": saved["poses"][role]["recorded"]}
        branches[role] = arm_branch(chain, names, q)
        if role != "reference":
            wrists[role] = wrist_family(configuration_key(chain, names, q))
            frames[role] = chain.fk(q)
    if None in branches.values() or len(set(branches.values())) != 1:
        raise ValueError("3G 기준·시작·끝 교시의 어깨 또는 팔꿈치 구성이 다릅니다.")
    if wrists["start"] != wrists["end"]:
        raise ValueError("3G 시작과 끝의 손목 구성이 다릅니다. 왕복 스캔에 사용할 두 자세를 다시 확인하세요.")
    start, end = frames["start"], frames["end"]
    travel = float((end[:3, 3] - start[:3, 3]) @ axis)
    x_start, x_end = float(start[:3, 0] @ axis), float(end[:3, 0] @ axis)
    if abs(travel) <= 1e-9 or x_start * x_end <= 0.0:
        raise ValueError("3G 저장 시작·끝의 이동 방향 또는 스캐너 방향을 구분할 수 없습니다.")
    scan = {"joint_names": names, "poses": poses, "first_direction": "S->E" if travel > 0.0 else "E->S",
            "tool_yaw_along_SE": 1 if x_start > 0.0 else -1, "wrist_family": wrists["start"],
            "preset": {"path": str(path), "sha256": sha256(contents).hexdigest()}}
    reference = poses["reference"]
    return {"schema": "hongik.cell_reference_posture/1", "joint_names": names, "joints_rad": reference["joints_rad"],
            "joints_deg": [round(degrees(q), 2) for q in reference["joints_rad"]],
            "source": f"H-BEAM PARAMS · 3G scan reference · {path}", "time": str(reference["recorded"]),
            "job": placement["lab_teach_placement"]["teach_file"]["path"], "hbeam_scan_teaching": scan}


def reference_move_step(position, velocity_scale):
    """Sequence row: joint move to the H-beam <position> scan reference posture (H-beam sequence 'to_ref' stage; the
    H-beam cut-only cleaner run starts with the 1G one, operator 2026-11-24)."""
    state = load_scan_postures(position)["poses"]["reference"]["joint_state"]
    return {"type": "named_pose", "pose_name": f"hbeam_scan_{position.lower()}_reference",
            "pose_label": f"H-beam {position} scan reference", "planning_group": "right_manipulator",
            "joint_names": tuple(state["names"]), "positions": tuple(state["positions_rad"]),
            "tcp_pose": None, "resolve_tcp_from_joints": True, "use_joint_planning": True,
            "velocity_scale": max(0.01, min(1.0, float(velocity_scale))), "touch_guard": False,
            "continue_after_touch": False}


def set_scan_posture(position, role, names, positions, source="current robot posture", now=None):
    """Designate one scan posture (reference / start / end) of the H-beam preset from a measured posture (operator
    2026-11-23: "스캔 기준 자세도 지정할 수 있게"). The other roles are kept; with no preset yet only the given role is
    stored (load_scan_postures then reports the missing ones). Returns the path."""
    if role not in SCAN_POSTURE_ROLES:
        raise ValueError(f"Unknown scan posture role: {role}")
    path = scan_postures_path(position)
    now = now or datetime.now().astimezone()
    doc = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.is_file() else {}
    if doc and (doc.get("schema") != SCAN_POSTURES_SCHEMA or doc.get("welding_position") != position):
        raise ValueError(f"Unexpected scan posture type in {path.name}")
    doc.setdefault("schema", SCAN_POSTURES_SCHEMA)
    doc.setdefault("welding_position", position)
    doc.setdefault("session_joint", SCAN_TEACH_JOINTS[position])
    doc.setdefault("teach_time", now.isoformat(timespec="seconds"))
    doc.setdefault("plate_normal_measured", False)
    doc["saved"] = now.isoformat(timespec="seconds")
    doc.setdefault("poses", {})[role] = {"recorded": now.isoformat(timespec="seconds"), "point_source": str(source),
                                         "joint_state": _joint_state(names, positions)}
    atomic_yaml(path, doc)
    return path


def scan_reference_override(joint, reference_path, global_input, *, use_saved_reference=False):
    """Select the arm winding reference. The placed seam supplies the separate optical geometry."""
    position = next((position for position, name in SCAN_TEACH_JOINTS.items() if name == joint), None)
    if position is None:
        return None
    path = scan_postures_path(position)
    if not path.is_file():
        return None
    placed_teach = global_input.get("lab_teach_placement", {}).get("teach_file")
    if use_saved_reference:
        row = load_scan_postures(position)["poses"]["reference"]
    else:
        preset = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        row = (preset.get("poses") or {}).get("reference") or {}
        if not row.get("point_source"):
            return None
        sources = preset.get("sources") or {}
        original_ref = sources.get("cell_reference") or {}
        if not original_ref.get("path") or Path(original_ref["path"]).resolve() != reference_path:
            return None
        if (not placed_teach or sources.get("teach") != placed_teach
                or sha256(reference_path.read_bytes()).hexdigest() != original_ref.get("sha256")):
            return None
        if (preset.get("schema") != SCAN_POSTURES_SCHEMA or preset.get("welding_position") != position
                or preset.get("session_joint") != joint):
            raise ValueError(f"Invalid scan reference preset: {path}")
    joints = _joint_state(row["joint_state"]["names"], row["joint_state"]["positions_rad"])
    return {
        "schema": "hongik.cell_reference_posture/1",
        "joint_names": joints["names"], "joints_rad": joints["positions_rad"],
        "joints_deg": [round(degrees(q), 2) for q in joints["positions_rad"]],
        "source": f"H-BEAM PARAMS · {position} scan reference · {path}",
        "time": str(row["recorded"]), "job": placed_teach["path"] if placed_teach else str(reference_path),
    }


def laser_target_model(which):
    y = END_Y_M[which] + (INSIDE_M if which == "s" else -INSIDE_M)
    return np.array([ROOT_X_M + OPENING_OFFSET_X_M, y, TOP_Z_M])


def load_reference(folder):
    """(reference joints {names, positions}, T_base_opt of the operator's teach) from <folder>/top_flange."""
    folder = Path(folder).expanduser() / "top_flange"
    posture = yaml.safe_load((folder / "cell_reference_posture.yaml").read_text())
    teach = yaml.safe_load((folder / "kiro_teach.yaml").read_text())
    T_base_opt = np.asarray(teach["start"]["teach_point"]["T_base_opt"], float)
    return {"names": tuple(posture["joint_names"]), "positions": tuple(float(v) for v in posture["joints_rad"])}, T_base_opt


def candidate_tcp_poses(which, base_from_model, world_from_base, ee_from_opt, T_base_opt_ref):
    """[(standoff_m, World <- ee_point 4x4, laser target World xyz)] in preference order."""
    target_base = (np.asarray(base_from_model, float) @ np.r_[laser_target_model(which), 1.0])[:3]
    R = np.asarray(T_base_opt_ref, float)[:3, :3]
    out = []
    for standoff in STANDOFFS_M[which]:
        if not SENSOR_WINDOW_M[0] <= standoff <= SENSOR_WINDOW_M[1]:
            continue
        T_base_opt = np.eye(4)
        T_base_opt[:3, :3] = R
        T_base_opt[:3, 3] = target_base - R[:, 2] * standoff
        world_ee = np.asarray(world_from_base, float) @ T_base_opt @ np.linalg.inv(np.asarray(ee_from_opt, float))
        out.append((standoff, world_ee, (np.asarray(world_from_base, float) @ np.r_[target_base, 1.0])[:3]))
    return out
