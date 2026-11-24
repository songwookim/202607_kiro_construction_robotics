"""Relate the taught H-beam 3G pass poses to a measured scan frame."""

from hashlib import sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from construct_robot.application.hbeam_sensing import read_report
from construct_robot.core.hbeam_placement import fixed_transform
from construct_robot.core.scan_reference import rotate_quat


SCHEMA = "construct_robot.hbeam_3g_weld_references/1"


def source_record(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}


def scan_frame(run):
    """Return the World pose of the scanned web frame, anchored at lower end E."""
    run = Path(run)
    result = read_report(run / "LAB_HBEAM_RESULT.json")
    if result.get("joint") != "web" or (result.get("capture") or {}).get("status") != "OK":
        raise ValueError("A completed web capture is required")
    ends = run / "ends"
    request = read_report(ends / "request.json")
    estimate = read_report(ends / "end_estimate.json")
    measured = read_report(ends / "measured_joint.json")
    if request.get("stage") != "pre_weld" or measured.get("joint_id") != "web":
        raise ValueError("A web measurement from the pre-weld estimator is required")
    if request["base_frame"] != estimate["frame"] or estimate["frame"] != measured["frame"]:
        raise ValueError("The scan and estimate use different coordinate frames")
    if not (estimate.get("endpoints_ready") or estimate.get("touch_ready")):
        raise ValueError("The scan has no located endpoint pair")
    observed = [name for name in ("S", "E") if measured["ends"][name]["observed"]]
    if not observed:
        raise ValueError("No endpoint is supported by scan observations")
    spec_info = request["joint_spec"]
    spec_bytes = Path(spec_info["path"]).read_bytes()
    if sha256(spec_bytes).hexdigest() != spec_info["sha256"]:
        raise ValueError("The scan's joint specification changed")
    spec = json.loads(spec_bytes)
    points = np.asarray([estimate["task_ends"][name]["point_base_mm"] for name in ("S", "E")], dtype=float) / 1000
    along = points[1] - points[0]
    length = float(np.linalg.norm(along))
    if points.shape != (2, 3) or not np.isfinite(length) or length < 0.001:
        raise ValueError("The scan has invalid endpoint coordinates")
    along /= length
    normal = np.asarray(measured["centerline"]["n"], dtype=float)
    normal -= (normal @ along) * along
    if not np.isfinite(normal).all() or np.linalg.norm(normal) < 1e-8:
        raise ValueError("The scan has an invalid plate normal")
    normal /= np.linalg.norm(normal)
    base_from_joint = np.eye(4)
    base_from_joint[:3, :3] = np.column_stack((along, np.cross(normal, along), normal))
    base_from_joint[:3, 3] = points[1]
    robot = run / "robot/robot_description.urdf"
    world_from_base = fixed_transform(ET.parse(robot).getroot(), "World", estimate["frame"])
    return {
        "run": run.name,
        "design_id": spec["scene"]["model"]["id"],
        "groove": spec["groove"],
        "nominal_length_mm": spec["length_mm"],
        "tcp_frame": request["tcp_frame"],
        "observed_ends": observed,
        "world_from_joint": (world_from_base @ base_from_joint).tolist(),
        "sources": {"estimate": source_record(ends / "end_estimate.json"), "section": source_record(ends / "measured_joint.json"),
                    "robot_description": source_record(robot)},
    }


def map_tcp(pose, transform):
    """Map one TCP position and orientation through a rigid transform."""
    return dict(position_m=(transform[:3, :3] @ pose["position_m"] + transform[:3, 3]).tolist(),
                orientation_xyzw=rotate_quat(transform[:3, :3], pose["orientation_xyzw"]).tolist())


def reference_frames(reference, current):
    baseline = reference["scan_reference"]
    if reference.get("schema") != SCHEMA or any(baseline[key] != current[key] for key in
                                                ("design_id", "groove", "nominal_length_mm", "tcp_frame")):
        raise ValueError("The saved 3G reference and the current joint or TCP do not match")
    return tuple(np.asarray(scan["world_from_joint"], dtype=float) for scan in (baseline, current))


def compare(reference, current):
    """Transfer each stored weld segment's poses to the current scan for review."""
    baseline = reference["scan_reference"]
    before, after = reference_frames(reference, current)
    move = after @ np.linalg.inv(before)
    anchor_delta = after[:3, 3] - before[:3, 3]
    axes = ("along_s_to_e", "across", "normal")
    passes = {}
    for number, saved in reference["passes"].items():
        passes[str(number)] = {
            "name": saved["name"], "weld_log": saved["weld_log"],
            "taught_tcp_world": {name: map_tcp(pose, move) for name, pose in saved["taught_tcp_world"].items()},
            "recorded_weld_tcp_world": {name: map_tcp(pose, move) for name, pose in saved["recorded_weld_tcp_world"].items()},
        }
    return dict(schema="construct_robot.hbeam_3g_weld_reference_comparison/1", frame="World",
                baseline_run=baseline["run"], baseline_observed_ends=baseline["observed_ends"], current_scan=current,
                anchor_E_shift_world_mm=(1000 * anchor_delta).tolist(),
                anchor_E_shift_joint_mm=dict(zip(axes, (1000 * before[:3, :3].T @ anchor_delta).tolist())),
                rotation_deg=float(np.degrees(np.arccos(np.clip((np.trace(move[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)))),
                passes=passes, status="REVIEW_REQUIRED", note=reference["alignment_note"])
