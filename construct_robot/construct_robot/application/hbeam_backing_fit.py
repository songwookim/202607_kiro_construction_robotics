"""H-beam placement from wire-tip touches on the 1G groove and the beam end (operator 2026-11-22).

Welding 1G keys (each a taught weld state):
  I / O / J  three top corners of the top-flange backing bar (design PLATE_WELD_REPL_V1_1_B_193, 20 x 240 mm, top
             z 1003 mm): I = robot side, right (right arm), O = robot side, left, J = far side, right
  K / L      the right-arm end of the top beam flange: the short column's flange top outer corners
             (COLUMN_725_flange_hi, x 1020, top 1016): K = far side, L = robot side
The wire tip is the TCP plus the current stick-out along the torch axis (tool +z). The H-beam is not level
(operator), so the fit is 6 DOF. The real beam end is ~16 mm farther along the beam than the design model (I-L 807 vs
790 mm on 11-22), so K / L fix the tilt and the turn (across / up in the model) but not the position along the beam;
the bar corners fix the groove itself in all three directions. Nothing here moves the robot; apply writes the site
placement YAML that moveit.launch.py puts into the robot model at the next start.
"""

from datetime import datetime
import math
import os
from pathlib import Path

import numpy as np
import yaml

from construct_robot.core.hbeam_placement import BASE_FRAME, PLACEMENT_SCHEMA

# key -> (taught weld state, model corner [mm]); robot's right = world -x = model +x; robot side = model y 280 / 300
BAR_CORNERS = {
    "I": ("weld_start", (230.0, 280.0, 1003.0)),
    "O": ("weld_start_wait", (210.0, 280.0, 1003.0)),
    "J": ("weld_end", (230.0, 520.0, 1003.0)),
}
FAR_CORNERS = {
    "K": ("weld_goal_wait", (1020.0, 500.0, 1016.0)),
    "L": ("weld_finish", (1020.0, 300.0, 1016.0)),
}
CORNERS = {**BAR_CORNERS, **FAR_CORNERS}
MAX_SIZE_ERROR_MM = 6.0            # touched distances vs the model (bar, beam-end width): larger = wrong corner / key
MAX_FAR_LENGTH_ERROR_MM = 30.0     # the beam end along the beam vs the model (11-22: +16 mm)
MAX_RESIDUAL_MM = 5.0
MAX_TILT_DEG = 5.0                 # model z vs base z: larger = wrong keys / corners
MAX_TOUCH_AGE_GAP_S = 3600.0       # all touches of one calibration within an hour
DEFAULT_STICKOUT_MM = 19.5


def default_placement_path():
    env = os.environ.get("CONSTRUCT_HBEAM_PLACEMENT")
    if env:
        return Path(env)
    return Path.home() / ".local/share/construct_robot_ros2/hongik_hbeam_01659f8/kiro_site/placement.yaml"


def taught_touches(state_dir, stickout_mm, world_from_base):
    """{key: {"state", "tip_base_m", "stamp"}} from the Welding 1G state files (measured captures only)."""
    from construct_robot.core.scan_reference import quat_matrix
    base_from_world = np.linalg.inv(np.asarray(world_from_base, float))
    out = {}
    for key, (state, _model) in CORNERS.items():
        path = Path(state_dir) / f"right_manipulator_{state}_state.yaml"
        if not path.is_file():
            raise ValueError(f"{key} ({state}) 저장 안 됨")
        doc = yaml.safe_load(path.read_text()) or {}
        provenance = doc.get("capture_provenance") or {}
        if provenance.get("capture_source") != "measured_joint_fk":
            raise ValueError(f"{key} ({state})는 찍은 값이 아님 ({provenance.get('capture_source') or 'IK / 복사'}): "
                             f"{key}로 다시 찍기")
        pose = doc["tcp_pose_world"]
        p = np.array([pose["position_m"][a] for a in "xyz"], float)
        q = [pose["orientation_xyzw"][a] for a in "xyzw"]
        tip_world = p + quat_matrix(q) @ np.array([0.0, 0.0, float(stickout_mm) * 1e-3])
        out[key] = {"state": state, "tip_base_m": (base_from_world @ np.r_[tip_world, 1.0])[:3],
                    "stamp": provenance.get("joint_state_timestamp") or path.stat().st_mtime}
    stamps = [t["stamp"] for t in out.values()]
    if max(stamps) - min(stamps) > MAX_TOUCH_AGE_GAP_S:
        old = min(out, key=lambda k: out[k]["stamp"])
        raise ValueError(f"{old} ({out[old]['state']})가 다른 점보다 한 시간 넘게 오래됨: {old}로 다시 찍기")
    return out


def _rodrigues(w):
    angle = float(np.linalg.norm(w))
    if angle < 1e-12:
        return np.eye(3)
    k = np.asarray(w, float) / angle
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * K @ K


def _kabsch(M, Y):
    cm, cy = M.mean(axis=0), Y.mean(axis=0)
    U, _s, Vt = np.linalg.svd((M - cm).T @ (Y - cy))
    R = Vt.T @ np.diag([1.0, 1.0, np.linalg.det(Vt.T @ U.T)]) @ U.T
    return R, cy - R @ cm


def _residuals(R, t, M, Y, full):
    """Per point, in the model axes: all three for the bar corners, across / up only for the beam-end corners."""
    out = []
    for m, y, all_axes in zip(M, Y, full):
        e = R.T @ (y - (R @ m + t))
        out.extend(e if all_axes else e[1:])
    return np.array(out)


def fit_rigid(touches, iterations=50):
    """6-DOF fit base <- model: Gauss-Newton from the Kabsch start (all five corners). {"matrix", "rpy_deg",
    "yaw_deg", "tilt_deg", "translation_mm", "residual_mm", "far_along_mm", "sizes_mm", "reasons"}."""
    keys = list(CORNERS)
    M = np.array([CORNERS[k][1] for k in keys]) * 1e-3
    Y = np.array([touches[k]["tip_base_m"] for k in keys], float)
    full = [k in BAR_CORNERS for k in keys]
    R, t = _kabsch(M, Y)
    for _ in range(iterations):
        r0 = _residuals(R, t, M, Y, full)
        J = np.zeros((r0.size, 6))
        for i in range(6):
            d = np.zeros(6)
            d[i] = 1e-7
            J[:, i] = (_residuals(_rodrigues(d[:3]) @ R, t + d[3:], M, Y, full) - r0) / 1e-7
        step = np.linalg.lstsq(J, -r0, rcond=None)[0]
        R, t = _rodrigues(step[:3]) @ R, t + step[3:]
        if np.linalg.norm(step) < 1e-10:
            break
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    in_model = {k: R.T @ (Y[i] - (R @ M[i] + t)) * 1e3 for i, k in enumerate(keys)}
    residual = {k: float(np.linalg.norm(e if k in BAR_CORNERS else e[1:])) for k, e in in_model.items()}
    far_along = {k: float(in_model[k][0]) for k in FAR_CORNERS}
    p = {k: touches[k]["tip_base_m"] for k in keys}
    sizes, reasons = {}, []
    for a, b in (("I", "O"), ("I", "J"), ("K", "L")):
        value = float(np.linalg.norm(p[a] - p[b]) * 1e3)
        nominal = float(np.linalg.norm(np.subtract(CORNERS[a][1], CORNERS[b][1])))
        sizes[f"{a}-{b}"] = value
        if abs(value - nominal) > MAX_SIZE_ERROR_MM:
            reasons.append(f"{a}-{b} {value:.1f} mm (모델 {nominal:.0f} mm): 꼭짓점 / 키 확인")
    for k, along in far_along.items():
        if abs(along) > MAX_FAR_LENGTH_ERROR_MM:
            reasons.append(f"{k}가 보 길이 방향으로 모델보다 {along:+.0f} mm: 꼭짓점 / 키 확인")
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, R[2, 2]))))
    if tilt > MAX_TILT_DEG:
        reasons.append(f"기울기 {tilt:.1f}° > {MAX_TILT_DEG:.0f}°: 꼭짓점 / 키 확인")
    if max(residual.values()) > MAX_RESIDUAL_MM:
        reasons.append(f"잔차 {max(residual.values()):.1f} mm > {MAX_RESIDUAL_MM:.0f} mm")
    rpy = [math.degrees(math.atan2(R[2, 1], R[2, 2])), math.degrees(-math.asin(max(-1.0, min(1.0, R[2, 0])))),
           math.degrees(math.atan2(R[1, 0], R[0, 0]))]
    return {"matrix": T, "rpy_deg": rpy, "yaw_deg": rpy[2], "tilt_deg": tilt, "translation_mm": (t * 1e3).tolist(),
            "residual_mm": residual, "far_along_mm": far_along, "sizes_mm": sizes, "reasons": reasons}


def placement_translation_yaw(doc):
    """(translation mm, yaw deg) of a placement doc (matrix or translation_m / rpy_deg), or None."""
    block = (doc or {}).get("model_in_base") or {}
    if "matrix" in block:
        T = np.asarray(block["matrix"], float)
        return (T[:3, 3] * 1e3).tolist(), math.degrees(math.atan2(T[1, 0], T[0, 0]))
    if "translation_m" in block:
        return [v * 1e3 for v in block["translation_m"]], float((block.get("rpy_deg") or [0, 0, 0])[2])
    return None


def apply_fit(fit, touches, stickout_mm, path=None, now=None):
    """Write the fit as the site placement (the previous file kept next to it). Returns (path, backup)."""
    if fit["reasons"]:
        raise ValueError("계산 결과가 기준을 넘음: " + " / ".join(fit["reasons"]))
    path = Path(path or default_placement_path())
    now = now or datetime.now()
    doc = yaml.safe_load(path.read_text()) if path.is_file() else {"schema": PLACEMENT_SCHEMA}
    backup = path.with_name(f"site_placement_before_{now:%Y%m%d_%H%M%S}.yaml")
    if path.is_file():
        backup.write_text(path.read_text())
    doc.pop("model_in_base", None)
    doc.update(
        schema=PLACEMENT_SCHEMA, placeholder=False, frame=BASE_FRAME,
        source=(f"KIRO H-beam position calibration {now:%Y-%m-%d %H:%M}: Welding 1G I/O/J on the top-flange backing bar "
                f"corners and K/L on the beam-end (short column flange top) corners; wire tip = TCP + "
                f"{float(stickout_mm):g} mm along the torch; 6-DOF fit (beam-end corners across / up only)"),
        model_in_base={"matrix": np.asarray(fit["matrix"], float).tolist()},
        sigma={"translation_mm": [3.0, 3.0, 3.0], "rotation_deg": [0.5, 0.5, 0.5], "at": "joint",
               "source": "fit residuals (robot / touch accuracy) over an 810 x 240 mm corner spread"},
        landmark_fit={"mode": "real", "time": now.isoformat(timespec="seconds"),
                      "method": "6-DOF: 3 backing-bar corners (x y z) + 2 beam-end corners (across / up)",
                      "residual_mm": fit["residual_mm"], "rpy_deg": fit["rpy_deg"], "sizes_mm": fit["sizes_mm"],
                      "beam_end_along_mm": fit["far_along_mm"],
                      "touches_base_m": {k: [float(v) for v in touches[k]["tip_base_m"]] for k in CORNERS},
                      "model_xyz_mm": {k: list(m) for k, (_s, m) in CORNERS.items()},
                      "wire_tip_tcp_m": [0.0, 0.0, float(stickout_mm) * 1e-3]})
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path, (backup if backup.is_file() else None)
