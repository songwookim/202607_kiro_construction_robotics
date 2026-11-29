"""What the H-beam development sequence predicted and what the robot really touched (operator 2026-11-28 "시퀀스
과정에서 예측한 홈과 실제 시작과 끝에 대한 모든 지점에 대해 rviz에 시각화").

One file per session, <session>/sequence_trace.json, World metres, per position and pass:
  scan: the scan's estimated groove sections (lip, bevel root, square root, square lip) as the estimator gave them
        and after the corner-touch registration (base_from_scan), the corner touches, the taught and the predicted
        (registered) weld START / GOAL wire tips.
  weld: what the weld did - the START touch contact, START / GOAL after the touch shift, and the recorded TCP path
        as wire tips (its first and last samples = the actual start and end).
A new scan of a pass replaces that pass's entry (its old weld no longer belongs to it). Display only: nothing here
feeds a target or a motion.
"""

from datetime import datetime
from pathlib import Path

import numpy as np

from construct_robot.application import hbeam_scan_weld as scans
from construct_robot.application.hbeam_p1_root import groove_sections
from construct_robot.application.hbeam_pass_arrival import NODES, tcp
from construct_robot.application.hbeam_sensing import read_report, write_report

SCHEMA = "construct_robot.hbeam_sequence_trace/1"
FILE = "sequence_trace.json"
MAX_PATH_POINTS = 400


def trace_path(session):
    return Path(session) / FILE


def load(session):
    doc = read_report(trace_path(session))
    if doc.get("schema") != SCHEMA:
        return dict(schema=SCHEMA, positions={})
    return doc


def _save(session, position, number, update):
    doc = load(session)
    entry = doc["positions"].setdefault(position, {}).setdefault(str(number), {})
    update(entry)
    write_report(trace_path(session), doc)
    return doc


def _now():
    return datetime.now().isoformat(timespec="seconds")


def _list(array):
    return np.round(np.asarray(array, dtype=float), 7).tolist()


def _tips(states, wire):
    wire_h = np.r_[wire, 1.]
    return {end: _list((tcp(states[node]) @ wire_h)[:3]) for end, node in NODES.items()}


def scan_layer(files, setup, number, wire):
    """The pass's current development target (its scan capture, fit and predicted states)."""
    from construct_robot.application import hongik_hbeam_development as development

    _path, target = development.load_target(files, setup, number, wire)
    capture = scans._scan(files, scans.checked_path(target["capture"]))
    wire = np.asarray(target["wire_tcp_m"], dtype=float)
    layer = dict(time=_now(), capture=capture.path.parent.name,
                 taught=_tips(development._config(files, setup, number)["states"], wire),
                 predicted=_tips(target["states"], wire))
    world = np.asarray(capture.world_from_base, dtype=float)
    fit = read_report(scans.checked_path(target["fit"]))
    sections = None
    try:
        sections, _along, _up = groove_sections(capture.measured)
    except (ValueError, KeyError, TypeError):
        pass
    if sections is not None:
        if candidate := capture.estimate.get("touch_candidate"):
            sections = sections + candidate["translation_m"]
        layer["estimated_sections"] = _list(sections @ world[:3, :3].T + world[:3, 3])
        if fit.get("fit"):
            registered = world @ development.scan_registration(files, capture, fit["fit"])
            layer["registered_sections"] = _list(sections @ registered[:3, :3].T + registered[:3, 3])
    if files.joint == "top_flange" and capture.request.get("stage") == "pre_weld":
        try:
            layer["raw"] = raw_layer(capture.path, world, layer["predicted"])
        except (OSError, ValueError, KeyError) as error:
            layer["raw_error"] = str(error)
    ends = fit.get("ends") or {}
    if set(ends) == set(NODES):
        touch_wire = np.r_[fit.get("wire_tcp_m", wire), 1.]
        layer["touches"] = {end: _list((tcp(ends[end]) @ touch_wire)[:3]) for end in NODES}
        layer["touch_landmark"] = fit.get("landmark")
    return layer


def raw_layer(result_path, world_from_base, predicted=None):
    """The capture's raw-point sections in World: {ends: {S/E: {landmarks, points}}, axes: {w, n}, end_of: {start,
    goal: S/E}} - what the laser really saw, next to the estimate."""
    from construct_robot.application.hbeam_raw_groove import diagnostic

    doc = diagnostic(result_path)
    rotation, origin = world_from_base[:3, :3], world_from_base[:3, 3]
    to_world = lambda rows: _list(np.asarray(rows, float) @ rotation.T + origin)     # noqa: E731
    ends = {end: dict(landmarks={name: to_world(point) for name, point in row["landmarks_base_m"].items()},
                      points=to_world(row["points_base_m"]))
            for end, row in doc["ends"].items()}
    out = dict(ends=ends, axes={axis: _list(rotation @ np.asarray(doc["axes_base"][axis], float)) for axis in "uwn"})
    if predicted:
        out["end_of"] = {end: min(ends, key=lambda name: np.linalg.norm(
            np.subtract(ends[name]["landmarks"]["root"], tip))) for end, tip in predicted.items()}
    return out


def scan_entry(session, position, number):
    return load(session)["positions"].get(position, {}).get(str(number), {}).get("scan")


def record_scan(session, position, number, layer):
    """A new scan of the pass: its entry starts over."""
    def update(entry):
        entry.clear()
        entry["scan"] = layer
    return _save(session, position, number, update)


def _wire_tip(position_m, quat_xyzw, wire):
    from construct_robot.core.scan_reference import quat_matrix
    return np.asarray(position_m, float) + quat_matrix(quat_xyzw) @ np.asarray(wire, float)


def _pose_xyzw(pose):
    return [getattr(pose.orientation, axis) for axis in "xyzw"]


def weld_layer(rows, tcp_samples, wire, predicted=None, *, fake_arc, result):
    """From the executed weld rows (their start_contact's start_touch_result) and the recorded TCP samples
    [(xyz, quat_xyzw), ...]."""
    wire = np.asarray(wire, dtype=float)
    layer = dict(time=_now(), fake_arc=bool(fake_arc), result=str(result))
    contact = next((row for row in rows or () if row.get("weld_scenario_stage") == "start_contact"), None)
    touch = (contact or {}).get("start_touch_result")
    if touch:
        nominal = contact.get("start_touch_nominal") or contact.get("tcp_pose") or (contact.get("points") or (None,))[-1]
        quat = _pose_xyzw(nominal) if nominal is not None else None
        delta = np.asarray(touch["delta_world_m"], dtype=float)
        layer["delta_mm"] = _list(delta * 1e3)
        if quat is not None:
            layer["contact"] = _list(_wire_tip(touch["touch_tcp_world_m"], quat, wire))
        if predicted:
            layer["registered"] = {end: _list(np.asarray(point) + delta) for end, point in predicted.items()}
    if tcp_samples:
        step = max(1, int(np.ceil(len(tcp_samples) / MAX_PATH_POINTS)))
        picked = list(tcp_samples[::step])
        if picked[-1] is not tcp_samples[-1]:
            picked.append(tcp_samples[-1])
        layer["path"] = [_list(_wire_tip(xyz, quat, wire)) for xyz, quat in picked]
    return layer


TOUCH_HISTORY = 50


def record_weld(session, position, number, layer):
    """The pass's weld layer; a START touch also goes to the session's touch history (how far the real contact was
    from the planned one, pass after pass - a growing value means the truth / calibration needs a new record)."""
    def update(entry):
        entry["weld"] = layer
    doc = _save(session, position, number, update)
    if "delta_mm" in layer:
        history = doc.setdefault("touch_history", [])
        history.append(dict(time=layer["time"], position=position, number=int(number), delta_mm=layer["delta_mm"],
                            fake_arc=layer["fake_arc"]))
        del history[:-TOUCH_HISTORY]
        write_report(trace_path(session), doc)
    return doc


def touch_summary(doc, position, number):
    """'' or 'START 터치 차이 last mm · 최근 n회 평균 mean mm' of one pass."""
    rows = [row for row in doc.get("touch_history", ()) if row["position"] == position and row["number"] == int(number)]
    if not rows:
        return ""
    norms = [float(np.linalg.norm(row["delta_mm"])) for row in rows[-5:]]
    return (f"{position} P{number} START 터치 차이 {norms[-1]:.1f} mm · 최근 {len(norms)}회 평균 {np.mean(norms):.1f} mm"
            + (" · 1 mm 초과: 정답 재기록 검토" if np.mean(norms) > 1. else ""))


PLAN_LABELS = {"robot_start": "INITIAL", "weld_wait": "WELD WAIT", "weld_start_wait": "START WAIT",
               "weld_start": "START", "weld_end": "GOAL", "weld_goal_wait": "GOAL WAIT", "weld_finish": "FINISH"}
STAGE_LABELS = {"start_wait": "START WAIT", "start_safe": "START SAFE", "start_contact": "START",
                "weld_motion": "GOAL", "goal_wait": "GOAL WAIT", "finish": "FINISH", "weld_wait": "WELD WAIT"}
MAX_MOTION_POINTS = 200


def _pose_tip(pose, wire):
    return _list(_wire_tip([getattr(pose.position, a) for a in "xyz"], _pose_xyzw(pose), wire))


def plan_layer(rows, states, wire, *, source="rows", error=None, obstacles=None):
    """The pass's motion as wire tips: nodes (each WAIT / START / GOAL / FINISH), straight motions as polylines
    and joint moves as links between nodes. Without rows (the build was refused) the states alone."""
    wire = np.asarray(wire, dtype=float)
    layer = dict(time=_now(), source=source, error=error, nodes=[], lines=[], joint_links=[])
    if obstacles:
        layer["obstacles"] = obstacles
    last = None
    if "robot_start" in states:
        last = _list((tcp(states["robot_start"]) @ np.r_[wire, 1.])[:3])
        layer["nodes"].append(dict(label="INITIAL", tip=last))
    if not rows:
        for name, label in PLAN_LABELS.items():
            if name in states and name != "robot_start":
                tip = _list((tcp(states[name]) @ np.r_[wire, 1.])[:3])
                layer["nodes"].append(dict(label=label, tip=tip))
                if last is not None:
                    layer["joint_links"].append([last, tip])
                last = tip
        return layer
    for row in rows:
        stage = row.get("weld_scenario_stage")
        label = STAGE_LABELS.get(stage, PLAN_LABELS.get(row.get("pose_name"), stage or row.get("pose_name")))
        if row.get("type") == "named_pose" and row.get("tcp_pose") is not None:
            tip = _pose_tip(row["tcp_pose"], wire)
            if last is not None:
                layer["joint_links"].append([last, tip])
            layer["nodes"].append(dict(label=label, tip=tip))
            last = tip
        elif row.get("type") == "motion" and row.get("points"):
            points = list(row["points"])
            step = max(1, int(np.ceil(len(points) / MAX_MOTION_POINTS)))
            picked = points[::step] + ([points[-1]] if (len(points) - 1) % step else [])
            tips = [_pose_tip(pose, wire) for pose in picked]
            if last is not None and np.linalg.norm(np.subtract(tips[0], last)) > 1e-4:
                layer["lines"].append([last, tips[0]])
            layer["lines"].append(tips)
            layer["nodes"].append(dict(label=label, tip=tips[-1]))
            last = tips[-1]
    return layer


def record_plan(session, position, number, layer):
    def update(entry):
        entry["plan"] = layer
    return _save(session, position, number, update)
