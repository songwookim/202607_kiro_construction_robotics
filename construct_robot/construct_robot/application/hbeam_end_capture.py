"""H-beam sequence scan without the Hongik server (operator 2026-11-24 "교시한 시작과 끝지점만 스캔해서 scan data만
저장 ... 시작과 끝지점은 계산은 하지만 실제로 값에는 반영안하는").

The Hongik scan plans its own view (~30 s before the arm moves) and after the 13:26 placement refused its approach.
Here the arm goes to the taught H-beam scan start posture (hbeam_scan_postures_<pos>.yaml 'start', the scanner view
of one seam end) and sweeps in a straight line to the taught scan end posture's TCP at SCAN_SPEED_M_S, keeping the
start attitude (operator "훑어야지 그 사이를 가면서"), while the KIRO recorder (nodes/scan_record_process, the same
recorder and line motion as the specimen direct scans) records the laser: <session>/<joint>/end_captures/<stamp>/
sweep/*_scan. Then a rough groove point per frame is taken - the deepest laser return near the line centre - and
each end is the World median of the frames nearest it, compared with the taught weld START / END wire tips. It is written next to the data
(end_estimate.json, "applied": false) and logged; NOTHING is applied to any weld pose.
"""

from datetime import datetime
import json
import math
from pathlib import Path
import time

import numpy as np
import yaml

from construct_robot.application.hbeam_sense_poses import load_scan_postures
from construct_robot.io.scan_cloud import recorded_world_points

SESSION = Path.home() / "scan_data" / "hbeam_session"
JOINTS = {"1G": "top_flange", "3G": "web"}
ENDS = ("start", "end")
SCAN_SPEED_M_S = 0.030         # the sweep's TCP speed (the specimen direct scans' default)
MAX_TILT_DEG = {"1G": 45.0, "3G": 90.0}     # the scan line's tilt from horizontal (3G: the vertical web seam)
SETTLE_S = 0.3                 # after the arm reached the scan start
END_FRAMES = 3                 # each end = the fitted groove line at this many frames nearest it
LINE_HALF_WIDTH_MM = 40.0      # the groove point is looked for within this of the laser line centre
DEPTH_WINDOW_MM = 60.0         # returns farther than this beyond the median surface are not the work (floor, ...)
MIN_FRAMES = 10
def _wire_tip_tcp_m():
    """The taught weld states' wire tip on the torch axis: the Connection tab's stick-out (operator 2026-11-28)."""
    from construct_robot.application.tcp_calibration import stickout_mm
    return stickout_mm() * 1e-3


def capture_root(position, session=SESSION):
    return Path(session) / JOINTS[position] / "end_captures"


def end_step(position, end, velocity_scale):
    """Sequence row: joint move to the taught scan posture of one seam end."""
    state = load_scan_postures(position)["poses"][end]["joint_state"]
    return {"type": "named_pose", "pose_name": f"hbeam_scan_{position.lower()}_{end}",
            "pose_label": f"H-beam {position} scan {end}", "planning_group": "right_manipulator",
            "joint_names": tuple(state["names"]), "positions": tuple(state["positions_rad"]),
            "tcp_pose": None, "resolve_tcp_from_joints": True, "use_joint_planning": True,
            "velocity_scale": max(0.01, min(1.0, float(velocity_scale))), "touch_guard": False,
            "continue_after_touch": False}


def capture_ends(node, position, sensor, velocity_scale, session_factory, *, say=None, stop_requested=None,
                 now=None, tcp_speed_m_s=None, settle_s=SETTLE_S, sleep=time.sleep):
    """Worker thread (ROBOT MOVES): joint move to the taught scan start posture, then the recorded straight sweep to
    the taught scan end (start attitude kept). Returns {"folder", "position", "sweep": scan folder, "length_mm"};
    raises with the reason (line refused, motion refused, recorder error, STOP)."""
    from construct_robot.core.scan_motion import ScanPose, build_scan_steps, check_scan_line
    say = say or (lambda _text: None)
    speed = SCAN_SPEED_M_S if tcp_speed_m_s is None else float(tcp_speed_m_s)
    run = capture_root(position) / (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    poses = {}
    for end in ENDS:
        step = end_step(position, end, velocity_scale)
        tcp = node._fk_pose_for_joints(step["planning_group"], step["joint_names"], step["positions"])
        poses[end] = ScanPose(step["joint_names"], step["positions"], tcp)
    max_tilt_deg = MAX_TILT_DEG[position]
    length, _tilt, change = check_scan_line(poses["start"], poses["end"], max_tilt_deg)
    approach, line = build_scan_steps(poses["start"].tcp, poses["start"], poses["end"], clearance_m=0.0,
                                      tcp_speed_m_s=speed, velocity_scale=velocity_scale, max_tilt_deg=max_tilt_deg)
    move = dict(end_step(position, "start", velocity_scale), tcp_pose=approach.step["tcp_pose"])
    if stop_requested is not None and stop_requested():
        raise RuntimeError("STOP")
    say(f"{position} 스캔 시작 자세로 이동 (ROBOT MOVES)")
    ok, text = node.run_sequence_named_pose(move, True)
    if not ok:
        raise RuntimeError(f"{move['pose_label']} 이동 실패: {text}")
    sleep(settle_s)
    if stop_requested is not None and stop_requested():
        raise RuntimeError("STOP")
    meta = {"kind": "hbeam_sweep_scan", "position": position, "joint": JOINTS[position],
            "scan_start_posture": {"names": list(poses["start"].joint_names), "positions_rad": list(poses["start"].positions)},
            "scan_end_posture": {"names": list(poses["end"].joint_names), "positions_rad": list(poses["end"].positions)},
            "length_mm": length * 1e3, "end_attitude_change_deg": change, "tcp_speed_m_s": speed,
            "note": "taught scan start -> end, start attitude kept; not applied to welds"}
    session = session_factory(dict(sensor, out_root=str(run / "sweep")), meta)
    say(f"{position} 스캔 · 레이저 ON · 시작 → 끝 {length * 1e3:.0f} mm, {speed * 1e3:.0f} mm/s (ROBOT MOVES)")
    session.start()
    try:
        ok, text = node.run_sequence_cartesian_motion(line.step, True)
    finally:
        recorded = session.stop()
    if not ok:
        raise RuntimeError(f"스캔 직선 이동 실패: {text}" + (" (기록 일부 저장)" if recorded.get("folder") else ""))
    if recorded.get("status") != "OK" or not recorded.get("folder"):
        raise RuntimeError(f"기록 실패: {recorded.get('message') or recorded.get('status')}")
    frames = (recorded.get("stats") or {}).get("frames")
    say(f"{position} 스캔 저장 · {frames} frames · {recorded['folder']}")
    return {"folder": str(run), "position": position, "sweep": recorded["folder"], "length_mm": length * 1e3}


def groove_picks(scan_dir):
    """Per usable frame the deepest return (largest optical z) within LINE_HALF_WIDTH_MM of the frame's median x and
    DEPTH_WINDOW_MM of its median z, in World (frames in recording order)."""
    with np.load(Path(scan_dir) / "scan.npz") as data:
        index, T = data["points_frame_index"], data["T_world_optical"]
        points = recorded_world_points(data, index=index, poses=T).astype(float)
    picks = []
    for i in range(len(T)):
        p = points[index == i]
        if len(p) < 10:
            continue
        local = (np.linalg.inv(T[i]) @ np.c_[p, np.ones(len(p))].T).T[:, :3] * 1e3      # optical frame, mm
        x, z = local[:, 0], local[:, 2]
        keep = (np.abs(x - np.median(x)) <= LINE_HALF_WIDTH_MM) & (np.abs(z - np.median(z)) <= DEPTH_WINDOW_MM)
        if np.count_nonzero(keep) >= 5:
            picks.append(p[keep][np.argmax(z[keep])])
    return np.asarray(picks).reshape(-1, 3)


def groove_ends(scan_dir, end_frames=END_FRAMES):
    """{"start", "end": {"point_world_m", "frames", "spread_mm"}}: a straight line fitted through the sweep's groove
    picks (picks farther than 3 x their median residual dropped, refitted), each end = that line at the first / last
    `end_frames` picks (median of their positions along it). ValueError when too few frames hold one."""
    picks = groove_picks(scan_dir)
    if len(picks) < max(MIN_FRAMES, 2 * end_frames):
        raise ValueError(f"{Path(scan_dir).name}: only {len(picks)} usable frames")
    keep = np.ones(len(picks), bool)
    for _ in range(2):
        centre = picks[keep].mean(axis=0)
        direction = np.linalg.svd(picks[keep] - centre)[2][0]
        along = (picks - centre) @ direction
        residual = np.linalg.norm(picks - centre - np.outer(along, direction), axis=1)
        keep = residual <= max(3.0 * np.median(residual[keep]), 0.5e-3)
    order = np.flatnonzero(keep)
    spread = float(np.median(residual[keep]) * 1e3)
    out = {}
    for end, rows in (("start", order[:end_frames]), ("end", order[-end_frames:])):
        point = centre + direction * float(np.median(along[rows]))
        out[end] = {"point_world_m": point.tolist(), "frames": int(len(rows)), "spread_mm": spread}
    return out


def taught_tips(position):
    """World wire tips of the H-beam P1 weld START / END (the newest hbeam_p1 posture of the task)."""
    from construct_robot.application.pass_postures import posture_file
    from construct_robot.core.scan_reference import quat_matrix
    doc = yaml.safe_load(posture_file(position, "hbeam_p1").read_text())
    out = {}
    for state in ("weld_start", "weld_end"):
        pose = doc["states"][state]["tcp_pose_world"]
        p = np.array([pose["position_m"][a] for a in "xyz"], float)
        out[state] = p + quat_matrix([pose["orientation_xyzw"][a] for a in "xyzw"]) @ [0.0, 0.0, _wire_tip_tcp_m()]
    return out


def estimate_ends(position, capture, *, tips=None):
    """Groove points of a capture_ends() result + their distance to the nearest taught weld end. Writes
    <run>/end_estimate.json ("applied": false). Returns (doc, one-line summary)."""
    tips = taught_tips(position) if tips is None else tips
    ends, parts = {}, []
    for end, row in groove_ends(capture["sweep"]).items():
        point = np.asarray(row["point_world_m"])
        name, tip = min(tips.items(), key=lambda item: np.linalg.norm(item[1] - point))
        delta = (point - tip) * 1e3
        row.update(nearest_taught=name, taught_tip_world_m=[float(v) for v in tip],
                   minus_taught_mm=[float(v) for v in delta], distance_mm=float(np.linalg.norm(delta)))
        ends[end] = row
        parts.append(f"{end} → {name} {np.linalg.norm(delta):.1f} mm (Δ {np.round(delta, 1).tolist()}, "
                     f"{row['frames']} frames ±{row['spread_mm']:.1f})")
    method = (f"deepest laser return within ±{LINE_HALF_WIDTH_MM:g} mm of the line centre; each end = the "
              f"line fitted through the sweep picks at its first / last {END_FRAMES} frames; compared with the taught P1 weld ends (wire tip = "
              f"TCP + {_wire_tip_tcp_m() * 1e3:g} mm)")
    doc = {"kind": "hbeam_end_estimate", "position": position, "time": datetime.now().isoformat(timespec="seconds"),
           "applied": False, "sweep": capture["sweep"], "method": method, "ends": ends}
    Path(capture["folder"], "end_estimate.json").write_text(json.dumps(doc, indent=2))
    return doc, f"{position} 끝점 계산 (참고용, 반영 안 함) · " + " / ".join(parts)
