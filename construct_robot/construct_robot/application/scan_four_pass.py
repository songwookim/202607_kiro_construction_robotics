"""Four-pass teaching from a corrected scan estimate and taught pass torch orientations (no robot motion).

Positions: the sensed groove (Hongik's aim points = wire tips) as they are when correction is None (default since
2026-10-15: the sensed corner is accurate), else with the reference correction.
Orientations: the operator sets the torch as it must weld and presses a key (Scan tab, orientation mode); only the
orientation is used (the joints are kept as the IK seed). One capture may serve several passes (I = passes 1 and 3).

Per pass k with its orientation q_k (World, TCP = right_manipulator_ee_point):
    start / goal       pass_target_tcp(k, end, q_k): the corrected wire tip of pass k, TCP = wire tip - L z(q_k)
    start / goal wait  the pass's own start / goal wire tip + WAIT_LIFT_M (5 mm, World +Z), TCP from q_k
    weld_wait          the start wire tip + WELD_WAIT_LIFT_M (100 mm, World +Z), q_k (approach before the pass)
    weld_finish        the goal wire tip + WELD_WAIT_LIFT_M (100 mm, World +Z), q_k (retreat after the pass)
    3G (standing plate, groove facing the robot): every lift runs along World +Y (toward the robot) instead of +Z.
    Pass 2 and legacy flat-plate P1 use the groove centre across the joint at their own wait heights.
    Flat-plate P1 with four-corner registration enters through the design opening before reaching its root aim.
Written per scan to ~/ros2_ws/weld_feedback/scan_four_pass_<scan>/ (Welding › 4-PASS: Load 4 references).
Written as construct_robot_pass_teaching_v1 pass_<k>.yaml (requires_ik: the 4-PASS section resolves the joints from
the TCP with MoveIt IK when a pass is applied).
"""

from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import yaml

from construct_robot.application.kiro_estimate import PLATE_WIRE_RADIUS_M

# 1G pass ends along the registered design length (operator 2026-11-29)
# START one wire radius inside the taught start (operator 2026-11-29 04:0x: at the taught start itself the P2 arc did not
# strike - the wire fed off the plate end along its 37 deg travel tilt); only the START moves, the GOAL keeps its station.
PLATE_START_INSET_M = PLATE_WIRE_RADIUS_M
PLATE_GOAL_INSET_M = PLATE_WIRE_RADIUS_M   # one wire radius inside the design GOAL end


def design_end_station_aim(estimate, end, aim):
    """aim moved along the seam to its 1G design-length station (START / GOAL inset from the registered design end),
    so an end measurement is taken where the wire will be, not at the observed overlap end."""
    from construct_robot.application.kiro_estimate import _groove_end_frame
    origin, u, _, _, inward, _ = _groove_end_frame(estimate, end)
    inset = PLATE_START_INSET_M if end == "start" else PLATE_GOAL_INSET_M
    aim = np.asarray(aim, float)
    return aim + (inset - float((aim - origin) @ u) * inward) * inward * u
from construct_robot.io.teaching_yaml import atomic_yaml

from construct_robot.application.scan_correction import (
    ENDS, history_dir, load_estimate_detail, pass_target_tcp, scan_teaching_dir,
)
from construct_robot.core.scan_reference import (
    SeamFrame, aim_from_tcp, map_torch_orientation, matrix_quat, plate_weave_direction, quat_matrix, rotate_quat, seam_rotation,
    tcp_from_aim, torch_angles,
)

PASSES = (1, 2, 3, 4)
# operator 2026-11-06: waits straight above each pass's own start / goal wire tip (World +Z)
WAIT_LIFT_M = 0.005             # weld start wait / goal wait
WELD_WAIT_LIFT_M = 0.100        # weld wait / weld finish (end)
# operator 2026-11-08: 3G lifts the waits along World +Y (toward the robot; the specimen stands at y ~ -1.8 m, the
# robot base at y = -0.5 m) as 1G lifts them along World +Z
LIFT_AXIS = {"1G": (0.0, 0.0, 1.0), "3G": (0.0, 1.0, 0.0)}
# operator 2026-11-09 (turned 3G specimen): the 3G waits stand on the scanned plate normal (toward the robot) - the
# wait -> pass end line runs parallel to the 90 deg face, so a turned specimen does not bring the wire into the wall
# or the bevel on the way in. LIFT_AXIS["3G"] is the fallback without a scanned normal.
# pose name, the end it sits above (each pass's own orientation)
ADDITIONAL_POSES = (("weld_wait", "start_wait"), ("weld_finish", "goal_wait"))
# Passes centred over the root gap in every workflow.
CENTRE_WAIT_PASSES = (2,)
# operator 2026-11-08: the 3G root pass (weaving, torch leaning toward the 90 deg face) runs on the groove centre line
# (root corner + half the root gap toward the 90 deg face) instead of the bevel root corner - a weave about the corner
# would put half of it into the bevel face. 1G keeps its layout.
CENTRED_ROOT_PASSES_3G = (1,)
# 3G fill (operator 2026-11-12 20:3x): the bevel face / root bead intersection read from the rescan
# (kiro_estimate.fill_aim_3g) instead of the design layout (the 1G P2 fillet against the 90 deg face)
FILL_TOE_PASSES_3G = (2,)
# 3G cap (operator 2026-11-12 22:2x): kiro_estimate.cap_aim_3g (opening rule, plate top + 1 mm, ends past defects)
CAP_PASSES_3G = (3,)
# 2026-11-08 14:28 (3G root, torch 22.5 deg toward the 90 deg face): the arc lands ~0.8 mm wall-ward of the wire tip and
# the bead sat on the wall; the flattest root (14:28) wove about a line 2.0 mm from the bevel root corner (0.45 mm
# bevel-side of the 4.8 mm gap's centre; the wire stays >= 0.6 mm, its radius, off the bevel face at +/-1.3 mm).
# Measured from the bevel corner, not via the scanned gap: in 3G the 90 deg face hides part of the floor (a new
# specimen read 4.26 mm, 14:48).
# Operator 2026-11-09 11:15: the root start is the centre of the root floor, not toward the wall (the 3.4 mm midway
# point of 10:00 went to the wall). Gap ~4.5 mm -> 2.25 mm from the bevel corner (the scanned gap reads 4.1: the 90 deg
# face hides part of the floor, so its half would sit 0.2 mm bevel-side).
ROOT_AIM_FROM_BEVEL_CORNER_3G_M = 0.00225
# Operator 2026-11-12 (no-arc root passes A / B on the specimen-model estimate): "gap_centre" (B) - the middle of the
# measured root gap - followed the root floor centre better than the fixed 2.25 mm (A, "bevel_corner"). The gap is
# trusted only from the specimen model (opening edges - design bevel width); a groove-interior estimate keeps A.
# Chosen by "root_aim" in four_pass_adjustment_3g.yaml (missing = "bevel_corner", the earlier behaviour).
# "wall_nominal" (operator 2026-11-12, after face touches confirmed the scanned 90 deg face within 0.1 mm): the root
# centre is half the NOMINAL gap (specimen spec, 5 mm - its tolerance is smaller than the sensing error) from the 90
# deg face, the sharply scanned edge; the bevel root corner is derived (bevel edge - design bevel width).
ROOT_AIM_MODES_3G = ("gap_centre", "bevel_corner", "wall_nominal")
# The taught torch orientations follow the specimen (operator 2026-11-06): each is stored with the scanned seam frame
# it was taught on and turned with the specimen (the current scan's seam frame) - the same work / travel angles on a
# turned or tilted specimen. A larger turn is not a misplaced 1G specimen: re-teach (or another position, e.g. 3G).
MAX_SEAM_TURN_DEG = 15.0
ENDPOINT_POSES = (("start_wait", "weld_start_wait"), ("start", "weld_start"),
                  ("goal_wait", "weld_goal_wait"), ("goal", "weld_end"))


# Operator-measured target adjustment of a weld position (scan_teaching/four_pass_adjustment_3g.yaml), applied to every
# generated pass of that position: tcp_shift_world_mm moves every pose (the real wire: TCP shift = model wire tip at the
# keyboard-taught groove corners - the scanned corner, 2026-11-09), goal_shift_world_mm moves the goal-side poses too
# (goal, goal wait, weld finish and the goal wire tip). The aims stay the scanned wire-tip targets except for the goal
# shift. Each component is limited to MAX_ADJUSTMENT_MM: a larger one is a misplaced specimen or a re-cut wire.
MAX_ADJUSTMENT_MM = 6.0
# Explicit pass placement translations are separate from the shared wire fit.
# Operator 2026-11-13 requested P2 +7.9 mm World Z at BOTH ends after every rescan.
MAX_PASS_TRANSLATION_MM = 10.0
GOAL_SIDE_POSES = ("goal", "goal_wait", "weld_finish")
START_SIDE_POSES = ("start", "start_wait", "weld_wait")


def lift_axis(position, detail=None):
    """Unit World direction the waits stand above the pass ends: 1G World +Z; 3G the scanned plate normal turned
    toward the robot (World +Y), World +Y without one."""
    fallback = np.asarray(LIFT_AXIS[position], float)
    normal = None if position == "1G" or detail is None else detail.get("plate_normal_world")
    if normal is None:
        return fallback
    normal = np.asarray(normal, float)
    norm = float(np.linalg.norm(normal))
    if not np.isfinite(norm) or norm < 1e-9:
        return fallback
    normal = normal / norm
    return normal if float(normal @ fallback) >= 0.0 else -normal


def root_aim_mode_3g(path=None):
    """The 3G root aim rule from the adjustment file ("root_aim"): "gap_centre" or "bevel_corner" (default)."""
    path = Path(path or adjustment_path("3G"))
    doc = (yaml.safe_load(path.read_text()) or {}) if path.is_file() else {}
    mode = str(doc.get("root_aim", "bevel_corner"))
    if mode not in ROOT_AIM_MODES_3G:
        raise ValueError(f"{path.name}: root_aim must be one of {ROOT_AIM_MODES_3G}")
    return mode


def root_gaps_mm(scan_dir):
    """(measured root gap, nominal root gap) [mm] of a scan's estimate (nominal: its specimen spec, else 5.0)."""
    import json
    est = json.loads((Path(scan_dir) / "hongik_estimate" / "estimate.json").read_text())
    measured = float((est.get("groove") or {}).get("root_gap_mm") or 5.0)
    nominal = float((est.get("specimen") or {}).get("root_gap_mm") or 5.0)
    return measured, nominal


def gap_from_specimen_model(scan_dir):
    """True when the scan's estimate took the root gap from the specimen model (opening edges), not the interior."""
    import json
    try:
        est = json.loads((Path(scan_dir) / "hongik_estimate" / "estimate.json").read_text())
    except (OSError, ValueError):
        return False
    return str((est.get("groove") or {}).get("method", "")).startswith("specimen")


def adjustment_path(position="3G"):
    return scan_teaching_dir() / f"four_pass_adjustment_{position.lower()}.yaml"


def load_target_adjustment(position="3G", path=None):
    """{"tcp_shift_world_m", "start_shift_world_m", "goal_shift_world_m" (3-vectors), "note", "file"} of a weld
    position; None without a
    file. ValueError for a malformed or out-of-bounds one."""
    path = Path(path or adjustment_path(position))
    if not path.is_file():
        return None
    doc = yaml.safe_load(path.read_text()) or {}
    out = {"note": str(doc.get("note", "")), "file": str(path)}
    for key in ("tcp_shift_world_mm", "start_shift_world_mm", "goal_shift_world_mm"):
        v = np.asarray(doc.get(key, (0.0, 0.0, 0.0)), float)
        if v.shape != (3,) or not np.all(np.isfinite(v)) or np.max(np.abs(v)) > MAX_ADJUSTMENT_MM:
            raise ValueError(f"{path.name}: {key} must be 3 numbers within ±{MAX_ADJUSTMENT_MM:g} mm")
        out[key.replace("_mm", "_m")] = v * 1e-3
    inset = float(doc.get("end_inset_mm", 0.0))
    if not np.isfinite(inset) or not 0.0 <= inset <= 5.0:
        raise ValueError(f"{path.name}: end_inset_mm must be within 0..5 mm")
    out["end_inset_m"] = inset * 1e-3
    translations = doc.get("pass_translation_world_mm", {})
    if not isinstance(translations, dict):
        raise ValueError(f"{path.name}: pass_translation_world_mm must be a mapping")
    out["pass_translation_world_m"] = {}
    for number, value in translations.items():
        if str(number) not in ("1", "2", "3", "4"):
            raise ValueError(f"{path.name}: invalid pass translation number {number}")
        vector = np.asarray(value, float)
        if (vector.shape != (3,) or not np.isfinite(vector).all()
                or np.linalg.norm(vector) > MAX_PASS_TRANSLATION_MM):
            raise ValueError(f"{path.name}: P{number} translation must be finite, length <= {MAX_PASS_TRANSLATION_MM:g} mm")
        out["pass_translation_world_m"][int(number)] = vector * 1e-3
    return out


def pass_target_adjustment(adjustment, number):
    """Effective shift recorded in each YAML, so cached reloads apply only a delta."""
    if adjustment is None:
        return None
    translation = adjustment.get("pass_translation_world_m", {}).get(number, np.zeros(3))
    return {**adjustment, "tcp_shift_world_m": adjustment["tcp_shift_world_m"] + translation}


FILE_POSES = {"start": ("weld_start", "weld_start_wait", "weld_wait"),
              "goal": ("weld_end", "weld_goal_wait", "weld_finish")}


def _end_inset_shifts(start, goal, inset_m):
    """Equal inward margins along the current working seam; never changes the measured ends."""
    vector = np.asarray(goal, float) - np.asarray(start, float)
    length = float(np.linalg.norm(vector))
    if not np.isfinite(length) or length <= 2.0 * inset_m or inset_m < 0.0 or not np.isfinite(inset_m):
        raise ValueError("working seam must be finite and longer than twice the end inset")
    shift = vector / length * inset_m
    return {"start": shift, "goal": -shift}


def sync_target_adjustment(folder, position="3G", stamp=None, *, passes=PASSES):
    """Bring a generated folder's pass files to the current adjustment file (operator 2026-11-09: an edited
    four_pass_adjustment_3g.yaml must show on Load 4 references, not only on the next scan). Each pass file records
    the adjustment it was made with; the start- / goal-side poses move by (current - recorded) tcp + end shift, the
    previous file kept in adjustment_backup/. Returns log lines ([] when nothing changed or nothing recorded)."""
    common = load_target_adjustment(position)
    if common is None:
        return []
    folder = Path(folder)
    stamp = stamp or datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    lines = []
    for k in passes:
        current = pass_target_adjustment(common, k)
        path = folder / f"pass_{k}.yaml"
        if not path.is_file():
            continue
        text = path.read_text()
        doc = yaml.safe_load(text) or {}
        made = doc.get("generated_from") or {}
        recorded = made.get("target_adjustment")
        if (made.get("weld_position") != position or not recorded or
                {"plate_posture", "plate_touch_offsets_seam_m", "plate_touch_transform_world"} & made.keys()):
            continue

        def vec(source, key):
            return np.asarray(source.get(key) if source.get(key) is not None else (0.0, 0.0, 0.0), float)

        cap_ends = position == "3G" and k in CAP_PASSES_3G and "cap_aim_3g" in made
        delta = {end: current["tcp_shift_world_m"] - vec(recorded, "tcp_shift_world_m") +
                 (0.0 if cap_ends else current[f"{end}_shift_world_m"] - vec(recorded, f"{end}_shift_world_m"))
                 for end in ("start", "goal")}
        old_inset, new_inset = float(recorded.get("end_inset_m", 0.0)), current["end_inset_m"]
        if not np.isfinite(old_inset) or not 0.0 <= old_inset <= 0.005:
            raise ValueError(f"{path.name}: invalid recorded end_inset_m")
        if all(np.max(np.abs(d)) < 1e-7 for d in delta.values()) and abs(new_inset - old_inset) < 1e-9:
            continue
        if old_inset or new_inset:
            points = {end: np.array([doc["poses"][names[0]]["tcp_pose_world"]["position_m"][a] for a in "xyz"])
                      for end, names in FILE_POSES.items()}
            # Remove the previous margin in the CURRENT seam direction (a
            # touch correction may have rotated it), then apply the new one.
            # Its original length is current length + 2 * old_inset.
            _end_inset_shifts(points["start"], points["goal"], 0.0)  # validates nonzero finite length
            direction = points["goal"] - points["start"]
            direction /= np.linalg.norm(direction)
            old_shift = {"start": direction * old_inset, "goal": -direction * old_inset}
            untrimmed = {end: points[end] - old_shift[end] + delta[end] for end in FILE_POSES}
            new_shift = _end_inset_shifts(untrimmed["start"], untrimmed["goal"], new_inset)
            delta = {end: delta[end] + new_shift[end] - old_shift[end] for end in FILE_POSES}
        backup = folder / "adjustment_backup"
        backup.mkdir(exist_ok=True)
        (backup / f"pass_{k}_{stamp}.yaml").write_text(text)
        for end, names in FILE_POSES.items():
            for name in names:
                position_m = doc["poses"][name]["tcp_pose_world"]["position_m"]
                for axis, d in zip("xyz", delta[end]):
                    position_m[axis] = float(position_m[axis]) + float(d)
        made["target_adjustment"] = {"file": current["file"], "note": current["note"],
                                     **{key: current[key].tolist() for key in
                                        ("tcp_shift_world_m", "start_shift_world_m", "goal_shift_world_m")},
                                     "end_inset_m": new_inset,
                                     "resynced": f"{stamp} (previous: adjustment_backup/pass_{k}_{stamp}.yaml)"}
        doc["requires_ik"] = True  # moved Cartesian targets invalidate the recorded execution joints
        normal = (doc.get("weave_geometry") or {}).get("normal_world")
        if normal is not None:
            points = [np.array([doc["poses"][name]["tcp_pose_world"]["position_m"][a] for a in "xyz"])
                      for name in ("weld_start", "weld_end")]
            doc["weave_geometry"]["transverse_vector_world"] = plate_weave_direction(*points, normal).tolist()
        atomic_yaml(path, doc)
        lines.append(f"P{k} moved to the current {Path(current['file']).name}: start "
                     + "({:+.2f}, {:+.2f}, {:+.2f})".format(*(delta['start'] * 1e3)) + " mm, goal "
                     + "({:+.2f}, {:+.2f}, {:+.2f})".format(*(delta['goal'] * 1e3)) + " mm")
    return lines


def orientation_path(weld_position="1G"):
    """The taught pass orientations of a weld position (3G: its own file, taught on a standing specimen)."""
    return scan_teaching_dir() / ("pass_orientations.yaml" if weld_position == "1G" else
                                  f"pass_orientations_{weld_position.lower()}.yaml")


def weld_feedback_dir():
    return Path.home() / "ros2_ws" / "weld_feedback"


def four_pass_root(position="1G"):
    """Where a position's four-pass results go (operator 2026-11-08: 1G and 3G results kept apart): weld_feedback (1G)
    or weld_feedback/3g (3G, beside the 3G weld logs)."""
    return weld_feedback_dir() if position == "1G" else weld_feedback_dir() / position.lower()


def four_pass_dir(scan_dir, position="1G"):
    """weld_feedback/scan_four_pass_<scan> (1G) or weld_feedback/3g/scan_four_pass_<scan>_3G."""
    suffix = "" if position == "1G" else f"_{position}"
    return four_pass_root(position) / f"scan_four_pass_{Path(scan_dir).expanduser().name}{suffix}"


def four_pass_position(folder):
    """The weld position a four-pass folder was generated for (pass_1.yaml generated_from.weld_position; folders
    without it - older 1G results, weld logs - are 1G)."""
    try:
        doc = yaml.load((Path(folder) / "pass_1.yaml").read_text(),
                        Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)) or {}
    except (OSError, yaml.YAMLError):
        return "1G"
    return str((doc.get("generated_from") or {}).get("weld_position") or "1G")


def four_pass_plate_normal(folder):
    """The scanned plate normal (World) stored with a four-pass folder's passes (weave_geometry.normal_world), else
    None. The normal does not depend on the hand-eye translation, so an older result of the same placement holds."""
    for k in PASSES:
        try:
            doc = yaml.safe_load((Path(folder) / f"pass_{k}.yaml").read_text()) or {}
        except (OSError, yaml.YAMLError):
            continue
        normal = (doc.get("weave_geometry") or {}).get("normal_world")
        if normal is not None:
            return [float(v) for v in normal]
    return None


def latest_four_pass_dir(position="1G"):
    """The newest generated four-pass folder of one weld position (None when there is none). Older 3G results were
    written into weld_feedback itself: they are found there too, by their pass files' weld position."""
    roots = {weld_feedback_dir(), four_pass_root(position)}
    # the files' time: re-writing a folder's passes does not change the folder's own mtime
    candidates = []
    for root in roots:
        for folder in root.glob("scan_four_pass_*"):
            path = folder / "pass_1.yaml"
            try:
                if path.is_file():
                    candidates.append((path.stat().st_mtime, folder))
            except OSError:
                continue  # a result can disappear while the GUI enumerates it
    # Sorting metadata first avoids parsing every historical pass on the Tk thread.
    # Still inspect the document: older 3G results also live in the 1G directory.
    # No cache: newly generated or rewritten passes must be visible immediately.
    for _mtime, folder in sorted(candidates, key=lambda item: item[0], reverse=True):
        if four_pass_position(folder) == position:
            return folder
    return None


def seam_frame_doc(scan_dir, detail=None):
    """{"u", "n", "scan"} of a scan's estimate (the specimen pose an orientation is taught on)."""
    frame = (detail or load_estimate_detail(scan_dir))["frame"]
    return {"u": [float(v) for v in frame.u], "n": [float(v) for v in frame.n], "scan": Path(scan_dir).name}


def save_pass_orientation(passes, quat_xyzw, joints, position, source, path=None, seam_frame=None, weld_position="1G"):
    """Store the taught torch orientation of passes (e.g. (1, 3)); joints = (names, positions) = the IK seed;
    seam_frame = seam_frame_doc of the specimen it was taught on (then it follows the specimen)."""
    passes = tuple(int(k) for k in passes)
    if not passes or any(k not in PASSES for k in passes):
        raise ValueError(f"passes must be within {PASSES}")
    q = np.asarray(quat_xyzw, float)
    if q.shape != (4,) or not np.all(np.isfinite(q)) or np.linalg.norm(q) < 1e-6:
        raise ValueError("invalid orientation")
    names, positions = joints
    if len(names) != 6 or len(positions) != 6:
        raise ValueError("the IK seed needs the six arm joints")
    path = Path(path or orientation_path(weld_position))
    doc = (yaml.safe_load(path.read_text()) if path.is_file() else None) or {}
    entries = doc.get("passes") or {}
    entry = {"orientation_xyzw": dict(zip("xyzw", (float(v) for v in q / np.linalg.norm(q)))),
             "captured_at_m": dict(zip("xyz", (float(v) for v in position))),
             "joint_state": {"names": [str(n) for n in names], "positions_rad": [float(v) for v in positions]},
             "captured_for": list(passes), "source": str(source), "saved": datetime.now().isoformat(timespec="seconds"),
             "weld_position": str(weld_position)}
    if seam_frame is not None:
        entry["seam_frame"] = {"u": [float(v) for v in seam_frame["u"]], "n": [float(v) for v in seam_frame["n"]],
                               "scan": str(seam_frame.get("scan", ""))}
    for k in passes:
        entries[k] = entry
    doc = {"format_version": 1, "frame": "World", "tcp_frame": "right_manipulator_ee_point",
           "note": "only the orientation is used; joint_state = IK seed", "passes": dict(sorted(entries.items()))}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


# the capture_source of a keyboard teach capture (weld_runtime_node); other sources are not taught truths
TAUGHT_CAPTURE_SOURCE = "measured_joint_fk"


def taught_3g_pose(name="weld_start", path=None):
    """A 3G weld teaching (I = weld_start, J = weld_end) when it is a keyboard teach capture: {"position", "quat",
    "joints" (names, positions), "stamp"}; None when missing or written by Load Selected Pass (a pass file's pose -
    2026-11-08 02:48 an old pass overwrote I and its torch attitude was taken for the passes) or derived by a script
    (e.g. a segment shifted along the seam): only a measured keyboard capture is a truth."""
    from construct_robot.io.teaching_yaml import teaching_config_dir
    path = Path(path or Path(teaching_config_dir()) / "welding_3g" / f"right_manipulator_{name}_state.yaml")
    if not path.is_file():
        return None
    doc = yaml.safe_load(path.read_text()) or {}
    if (doc.get("capture_provenance") or {}).get("capture_source") != TAUGHT_CAPTURE_SOURCE:
        return None
    tcp, joints = doc["tcp_pose_world"], doc["joint_state"]
    return {"position": [float(tcp["position_m"][k]) for k in "xyz"],
            "quat": [float(tcp["orientation_xyzw"][k]) for k in "xyzw"],
            "joints": (list(joints["names"]), [float(v) for v in joints["positions_rad"]]),
            "stamp": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")}


def adopt_3g_weld_start_orientation(scan_dir, teaching_path=None):
    """Operator 2026-11-08: the 3G torch posture is the one taught at I (weld_start, Welding · 3G). Stored as the 3G
    orientation of all four passes on this scan's seam frame (I is taught on the specimen just scanned), its joints
    as the IK seed. Returns the stored source text, or None when there is no taught 3G I (missing, or a pose loaded
    from a pass file): the saved 3G orientations stay."""
    taught = taught_3g_pose("weld_start", teaching_path)
    if taught is None:
        return None
    source = f"Welding 3G I (weld_start) {taught['stamp']}"
    save_pass_orientation(PASSES, taught["quat"], taught["joints"], taught["position"],
                          source, seam_frame=seam_frame_doc(scan_dir), weld_position="3G")
    return source


def load_pass_orientations(path=None, weld_position="1G"):
    """{k: {"quat", "joints" (names, positions), "captured_for", "source", "saved", "weld_position"}} of the taught
    passes. 3G: the orientations taught on a standing specimen; a pass not taught there falls back to its 1G
    orientation (carried to the vertical seam by four_pass_targets)."""
    if path is None and weld_position != "1G":
        out = load_pass_orientations(orientation_path("1G"))
        out.update(load_pass_orientations(orientation_path(weld_position)))
        return out
    path = Path(path or orientation_path())
    if not path.is_file():
        return {}
    out = {}
    for k, e in ((yaml.safe_load(path.read_text()) or {}).get("passes") or {}).items():
        out[int(k)] = {"quat": np.array([e["orientation_xyzw"][a] for a in "xyzw"], float),
                       "joints": (tuple(e["joint_state"]["names"]), tuple(e["joint_state"]["positions_rad"])),
                       "captured_for": tuple(e.get("captured_for") or (k,)), "source": e.get("source", ""),
                       "saved": e.get("saved", ""), "seam_frame": e.get("seam_frame"),
                       "weld_position": e.get("weld_position", "1G")}
    return out


def orientation_angles(scan_dir, orientations, detail=None):
    """{k: (travel, work) deg} of the taught orientations in the estimate's seam frame (Hongik convention, travel
    along this estimate's start -> goal)."""
    detail = detail or load_estimate_detail(scan_dir)
    frame, p1 = detail["frame"], detail["passes"][0]
    travel_sign = 1.0 if float((p1["aim_goal"] - p1["aim_start"]) @ frame.u) >= 0.0 else -1.0
    return {k: torch_angles(o["quat"], frame, travel_sign, detail["bevel_sign_w"]) for k, o in orientations.items()}


def specimen_orientation(orientation, current_frame):
    """(quat, turn deg): a taught orientation turned with the specimen from its seam frame to current_frame
    ({"u", "n"}); unchanged (turn None) for an orientation taught without a seam frame."""
    reference = orientation.get("seam_frame")
    if not reference:
        return np.asarray(orientation["quat"], float), None
    R, angle = seam_rotation(reference, current_frame)
    if angle > MAX_SEAM_TURN_DEG:
        raise ValueError(f"the specimen is turned {angle:.1f} deg from where the torch orientation was taught "
                         f"(scan {reference.get('scan', '?')}; limit {MAX_SEAM_TURN_DEG:.0f} deg): re-teach the pass "
                         "orientations on this specimen")
    return rotate_quat(R, orientation["quat"]), angle


WELD_POSITIONS = ("1G", "3G")


def seam_axes(detail):
    """3x3 [travel, toward the bevel, plate normal] of an estimate (travel = pass 1 start -> goal)."""
    frame, p1 = detail["frame"], detail["passes"][0]
    travel = frame.u if float((p1["aim_goal"] - p1["aim_start"]) @ frame.u) >= 0.0 else -frame.u
    bevel = frame.w * (1.0 if int(detail["bevel_sign_w"]) >= 0 else -1.0)
    return np.c_[travel, bevel, frame.n]


def reference_scan_dir(name):
    """A scan folder by name (1G or 3G recordings)."""
    from construct_robot.io.scan_paths import scan_results_root, scan_results_root_3g
    for root in (scan_results_root(), scan_results_root_3g()):
        if (root / str(name) / "hongik_estimate" / "estimate.json").is_file():
            return root / str(name)
    return None


def transferred_orientation(orientation, target_axes, keep_roll=False):
    """A torch orientation taught on another specimen pose (its seam_frame scan) carried to target_axes
    (seam_axes): the torch axis keeps its travel (push / drag) and work (toward the bevel) components; the tool x
    axis keeps its seam components, y completes a right-handed frame (the roll mirrors when the travel direction
    relative to the bevel side changed, e.g. a 1G E->S teaching for a 3G S->E uphill weld).
    keep_roll: the tool x axis stays as close as possible to the taught one in World instead (the roll does not
    matter to the arc; the wrist stays where the operator taught it - a 3G orientation taught at the standing plate)."""
    reference = orientation.get("seam_frame")
    folder = reference_scan_dir(reference.get("scan")) if reference else None
    if folder is None:
        raise ValueError("the pass orientation has no reference scan (re-teach it with a scan estimate)")
    from construct_robot.application.scan_correction import load_estimate_detail
    M = np.asarray(target_axes, float) @ seam_axes(load_estimate_detail(folder)).T
    return map_torch_orientation(orientation["quat"], M, keep_roll=keep_roll)


def check_seam_turn(orientation, current_frame):
    """The seam line and plate normal of a turned-over 1G specimen still within MAX_SEAM_TURN_DEG of the taught
    ones (the line's direction does not matter)."""
    reference = orientation.get("seam_frame") or {}
    if not reference:
        return
    u0, n0 = (np.asarray(reference[k], float) for k in ("u", "n"))
    u1, n1 = (np.asarray(current_frame[k], float) for k in ("u", "n"))
    line = np.degrees(np.arccos(min(1.0, abs(float(u0 @ u1)) / (np.linalg.norm(u0) * np.linalg.norm(u1)))))
    normal = np.degrees(np.arccos(np.clip(float(n0 @ n1) / (np.linalg.norm(n0) * np.linalg.norm(n1)), -1.0, 1.0)))
    if max(line, normal) > MAX_SEAM_TURN_DEG:
        raise ValueError(f"the specimen is turned {max(line, normal):.1f} deg from where the torch orientation was "
                         f"taught (scan {reference.get('scan', '?')}; limit {MAX_SEAM_TURN_DEG:.0f} deg): re-teach the "
                         "pass orientations on this specimen")


def bevel_side_changed(orientation, target_axes):
    """True when the bevel lies on the other side of the travel than on the scan the orientation was taught on
    (seam_axes handedness differs); False when unknown."""
    reference = orientation.get("seam_frame")
    folder = reference_scan_dir(reference.get("scan")) if reference else None
    if folder is None:
        return False
    from construct_robot.application.scan_correction import load_estimate_detail
    return bool(np.linalg.det(seam_axes(load_estimate_detail(folder))) * np.linalg.det(target_axes) < 0)


def posture_quat_3g(k):
    """(weld_start orientation xyzw, posture file name) of 3G pass k's newest pass posture (root / fill / cap), or
    None (no posture for the pass: the shared 3G pass orientation as before)."""
    from construct_robot.application.pass_postures import POSTURE_NAMES_3G, load_pass_posture
    name = POSTURE_NAMES_3G.get(int(k))
    if name is None:
        return None
    try:
        posture = load_pass_posture("3G", name)
    except (OSError, ValueError):
        return None
    q = posture["orientations"].get("weld_start")
    return None if q is None else (q, posture["source"].name)


def load_fill_reference(path=None):
    """Optional P2-only empirical aim residual, distinct from all-pass TCP calibration.

    Components are end-inward, toward bevel, plate normal (mm). The two end
    measurements stay separate; no length scaling or update of the scan itself.
    """
    path = Path(path or scan_teaching_dir() / "fill_aim_reference_3g.yaml")
    if not path.is_file():
        return None
    doc = yaml.safe_load(path.read_text()) or {}
    if not doc.get("enabled", False):
        return None
    if doc.get("schema") != "fill_aim_reference_3g_v1":
        raise ValueError(f"{path}: unsupported P2 reference schema")
    for end in ENDS:
        v = np.asarray(doc["residual_inward_bevel_normal_mm"][end], float)
        if v.shape != (3,) or not np.isfinite(v).all() or np.max(np.abs(v)) > MAX_ADJUSTMENT_MM:
            raise ValueError(f"{path}: {end} P2 residual must be finite and within ±{MAX_ADJUSTMENT_MM:g} mm")
    return {**doc, "file": str(path)}


def apply_fill_reference(scan_dir, end, aim, info, reference):
    """Carry a taught P2 residual with this scan's local end frame, exactly once.

    A bead-toe residual must not be used on a fallback/design target. Teaching
    includes sensing, TCP and contact errors: this is target calibration, not a
    claim that the measured bead surface has become more accurate.
    """
    import json
    from construct_robot.application.kiro_estimate import ESTIMATE_DIR, _groove_end_frame
    if reference is None:
        return aim, info
    if info.get("method") != reference["baseline_method"]:
        reason = f"P2 {end}: taught reference not applied; {info.get('reason', info.get('method'))}"
        return aim, {**info, "target_review_required": reason, "taught_reference": {
            "file": reference["file"], "id": reference["id"], "applied": False,
            "reason": reason}}
    est = json.loads((Path(scan_dir) / ESTIMATE_DIR / "estimate.json").read_text())
    _, u, w, n, inward, _ = _groove_end_frame(est, end)
    basis = np.c_[u * inward, w, n]
    delta = basis @ (np.asarray(reference["residual_inward_bevel_normal_mm"][end], float) * 1e-3)
    corrected = np.asarray(aim, float) + delta
    return corrected, {**info, "taught_reference": {
        "file": reference["file"], "id": reference["id"], "applied": True,
        "reference_scan": reference["reference_scan"],
        "raw_aim_world_m": np.asarray(aim, float).tolist(),
        "corrected_aim_world_m": corrected.tolist(), "delta_world_m": delta.tolist(),
        "residual_inward_bevel_normal_mm": reference["residual_inward_bevel_normal_mm"][end]}}


def load_cap_reference(path=None):
    """P3 rule fitted to taught wire tips: per-end inset, opening fraction, top offset.

    Unlike a world-coordinate anchor or a residual from the defect-skipping
    heuristic, this is evaluated on each new scan's section and end frame.
    """
    path = Path(path or scan_teaching_dir() / "cap_aim_reference_3g.yaml")
    if not path.is_file():
        return None
    doc = yaml.safe_load(path.read_text()) or {}
    if not doc.get("enabled", False):
        return None
    if doc.get("schema") not in ("cap_aim_reference_3g_v1", "cap_aim_reference_3g_v2"):
        raise ValueError(f"{path}: unsupported P3 reference schema")
    offset = np.asarray(doc.get("origin_offset_travel_bevel_normal_mm", [0., 0., 0.]), float)
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError(f"{path}: cap origin offset must have three finite components")
    if np.any(offset) and doc.get("schema") != "cap_aim_reference_3g_v2":
        raise ValueError(f"{path}: a cap origin offset requires schema v2")
    for end in ENDS:
        row = doc.get("ends", {}).get(end, {})
        values = np.asarray([row.get(k, np.nan) for k in
                             ("inset_mm", "opening_fraction", "above_top_mm")], float)
        if not np.isfinite(values).all() or not 0.0 <= values[1] <= 1.0:
            raise ValueError(f"{path}: {end} needs finite inset/top offset and opening fraction in [0, 1]")
    return {**doc, "file": str(path)}


def apply_cap_reference(scan_dir, end, aim, info, reference, *, estimate=None):
    """Replace the P3 geometric rule, preserving raw diagnostics and current scan geometry.

    The fitted inset replaces defect skipping; subtracting the old 8 mm inset
    from a fresh sound end would otherwise place it outside the new specimen.
    Negative taught inset is retained explicitly (teaching/end uncertainty).
    This affects wire-tip position only, not the saved cap torch orientation.
    """
    import json
    from construct_robot.application.kiro_estimate import ESTIMATE_DIR, _groove_end_frame
    if reference is None:
        return aim, info
    if info.get("method") != "cap_rule":
        reason = f"P3 {end}: taught cap rule needs a scanned section/end frame"
        return aim, {**info, "target_review_required": reason}
    est = estimate if estimate is not None else json.loads((Path(scan_dir) / ESTIMATE_DIR / "estimate.json").read_text())
    origin, u, w, n, inward, length = _groove_end_frame(est, end)
    rule = reference["ends"][end]
    along = float(rule["inset_mm"]) * 1e-3
    across = float(info["opening_mm"]) * float(rule["opening_fraction"]) * 1e-3
    depth = float(est["groove"].get("depth_mm") or 10.0) * 1e-3
    height = depth + float(rule["above_top_mm"]) * 1e-3
    insets = [float(reference["ends"][e]["inset_mm"]) * 1e-3 for e in ENDS]
    if max(abs(v) for v in insets) >= length / 2 or sum(insets) >= length or height <= 0:
        raise ValueError("P3 taught cap rule is incompatible with this scanned section/length")
    # A two-end empirical scan-to-wire translation is separate from the section
    # placement rule. Travel direction is START->GOAL regardless of scan order.
    offset = np.asarray(reference.get("origin_offset_travel_bevel_normal_mm", [0., 0., 0.]), float)
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError("invalid P3 cap origin offset")
    travel = u * (inward if end == "start" else -inward)
    origin_delta = np.c_[travel, w, n] @ offset * .001
    corrected = origin + origin_delta + u * inward * along + w * across + n * height
    return corrected, {"method": "cap_taught_rule", "reason": "per-end I/J rule on the current scan",
        "aim_across_mm": across * 1e3, "aim_height_mm": height * 1e3,
        "end_inset_mm": along * 1e3, "opening_mm": info["opening_mm"],
        "taught_reference": {"id": reference["id"], "file": reference["file"], "applied": True,
            "reference_scan": reference["reference_scan"], "rule": dict(rule),
            "origin_offset_travel_bevel_normal_mm": offset.tolist(),
            "origin_offset_world_m": origin_delta.tolist(),
            "raw_rule": dict(info), "raw_aim_world_m": np.asarray(aim, float).tolist(),
            "corrected_aim_world_m": corrected.tolist()}}


def registered_design_detail(detail, estimate):
    keys = ("E", "S") if estimate.get("weld_direction") == "E->S" else ("S", "E")
    nominal = {f"aim_{end}": estimate["ends"][key]["point_m"] for end, key in zip(ENDS, keys, strict=True)}
    frame = SeamFrame.from_estimate(estimate["u"], estimate["n_plate"])
    return dict(detail, frame=frame, bevel_sign_w=estimate["bevel_sign_w"],
                passes=[dict(detail["passes"][0], **nominal), *detail["passes"][1:]])


def four_pass_targets(scan_dir, correction, orientations, relative="design_layout", lift_m=WAIT_LIFT_M,
                      position="1G", *, passes=PASSES, plate_offsets=None, plate_postures=None, plate_after_pass=0,
                      wire_tcp_m=None, plate_transform=None, plate_transforms=None, plate_section=None, plate_initial_scan=None):
    """{k: {endpoint: (tcp xyz, quat xyzw)}} for start_wait / start / goal_wait / goal of passes 1-4.
    position "3G" (standing plate, vertical seam): the taught (1G) orientations are carried to this seam
    (transferred_orientation) and the waits lift along World +Y (toward the robot) instead of World +Z."""
    if position not in WELD_POSITIONS:
        raise ValueError(f"position must be one of {WELD_POSITIONS}")
    if plate_transform is not None and plate_offsets is not None:
        raise ValueError("Flat-plate touch correction must be supplied once")
    passes = tuple(passes)
    if not passes or len(set(passes)) != len(passes) or not set(passes) <= set(PASSES):
        raise ValueError("passes must be a nonempty subset of 1, 2, 3, 4")
    if plate_transforms is not None and (plate_transform is not None or plate_offsets is not None
                                         or set(plate_transforms) != set(passes)):
        raise ValueError("Supply one flat-plate touch transform for each generated pass")
    missing = [k for k in passes if k not in orientations]
    if missing:
        raise ValueError("teach the torch orientation of pass(es) " + ", ".join(map(str, missing)) +
                         " first (Scan tab, orientation keys: I = passes 1 + 3, O = pass 2, P = pass 4)")
    detail = (load_estimate_detail(scan_dir) if wire_tcp_m is None else
              load_estimate_detail(scan_dir, wire_tcp_m=wire_tcp_m))
    allowed_passes = detail.get("allowed_passes", PASSES)
    if not set(passes) <= set(allowed_passes):
        allowed = ", ".join(f"P{k}" for k in allowed_passes)
        raise ValueError(f"this surface-band estimate is for {allowed} cap only; rescan the groove for other passes")
    if [r["k"] for r in detail["passes"]] != list(PASSES):
        raise ValueError(f"the estimate has passes {[r['k'] for r in detail['passes']]}, expected 1-4")
    from construct_robot.application.kiro_estimate import (
        adjust_plate_aim_to_bead, cap_aim_3g, estimate_points, fill_aim_3g, plate_square_wall_aim,
        apply_plate_end_feature, plate_rescan_initial, plate_rescan_end_feature, plate_fill_toe_aim, registered_plate_estimate,
        start_registered_plate_estimate, to_groove_centre, flat_plate_metadata,
    )
    design_detail = detail
    section_args = {}
    if plate_section is not None:
        estimate = registered_plate_estimate(scan_dir, plate_section)
        section_args = {"estimate": estimate}
        design_detail = registered_design_detail(detail, estimate)
    if position == "3G":
        p1 = next(r for r in detail["passes"] if r["k"] == 1)
        drop = float(p1["aim_start"][2]) - float(p1["aim_goal"][2])
        if drop > 0.0:
            raise ValueError(f"the 3G estimate welds downhill (start {drop * 1e3:.0f} mm above the goal): re-run the "
                             "3G estimate - 3G welds uphill, start = the lower plate end")
    up = lift_axis(position, detail)
    legacy_adjustment = load_target_adjustment(position) if position != "1G" else None
    common_adjustment = legacy_adjustment if plate_postures is None else None
    plate_inset = (legacy_adjustment or {}).get("end_inset_m", 0.0) if plate_postures is not None else 0.0
    fill_reference = (load_fill_reference() if position == "3G" and plate_postures is None
                      and set(passes) & set(FILL_TOE_PASSES_3G) else None)
    cap_reference = load_cap_reference() if position == "3G" and set(passes) & set(CAP_PASSES_3G) else None
    if plate_postures is not None and cap_reference is not None:
        # The taught section rule is geometric. The flat-plate touch fit supplies the scan-to-wire correction.
        cap_reference = {key: value for key, value in cap_reference.items() if key != "origin_offset_travel_bevel_normal_mm"}
    root_aim = None
    if position == "3G":
        root_aim = root_aim_mode_3g()
        if plate_section is None and root_aim in ("gap_centre", "wall_nominal") and not gap_from_specimen_model(scan_dir):
            root_aim = "bevel_corner"                 # the interior estimate's gap is not trusted (90 deg face)
    out = {}
    current = {"u": detail["frame"].u, "n": detail["frame"].n}
    # A pre-weld plate scan measures the groove. A previous bead is required for the measured toe and defect rules.
    scan_points = None
    axes = seam_axes(detail)
    for k in passes:
        touch_transform = plate_transforms[k] if plate_transforms is not None else plate_transform
        nominal_root = plate_section if k == 1 else None
        wait_axis = plate_section.section_axes[:, 1] if plate_section is not None else up
        wait_height = float(lift_m)
        centre_wait = k in CENTRE_WAIT_PASSES or (plate_postures is not None and k == 1)
        adjustment = pass_target_adjustment(common_adjustment, k)
        states = plate_postures[k]["states"] if plate_postures is not None else {}
        if plate_postures is not None:
            q, turn = states["weld_start"]["orientation_xyzw"], None
        elif position == "1G" and bevel_side_changed(orientations[k], axes):
            # the specimen turned over (bevel and 90 deg face swapped) or the weld direction reversed relative to the
            # bevel: a rotation would tilt the torch toward the wrong face - carry the travel / work angles instead
            q, turn = transferred_orientation(orientations[k], axes), None
            check_seam_turn(orientations[k], current)
        elif position == "1G":
            q, turn = specimen_orientation(orientations[k], current)
        elif orientations[k].get("weld_position") == position:
            # taught at a standing plate: travel / work angles follow this specimen, the wrist stays as taught
            check_seam_turn(orientations[k], current)
            q, turn = transferred_orientation(orientations[k], axes, keep_roll=True), None
        else:
            q, turn = transferred_orientation(orientations[k], axes), None
        posture = posture_quat_3g(k) if position == "3G" and plate_postures is None else None
        if posture is not None:
            # operator 2026-11-12 22:3x: each 3G pass welds in its own posture (P1 root, P2 fill, P3 cap); the TCP is
            # made with it so the wire tip stays on the aim (Apply P# sets the same orientation - no tip shift)
            q, turn = np.asarray(posture[0], float), None
        L = next(r["L_m"] for r in detail["passes"] if r["k"] == k)
        row = {"seam_turn_deg": turn, "position": position}
        if nominal_root is not None:
            gap = nominal_root.nominal_gap_m
            root_from_wall = gap
            if position == "3G":
                root_from_wall = gap / 2.
                if root_aim == "bevel_corner":
                    root_from_wall = gap - min(ROOT_AIM_FROM_BEVEL_CORNER_3G_M, gap / 2.)
                row["root_aim_3g"] = root_aim
            depth = nominal_root.nominal_depth_m
            opening_centre = nominal_root.nominal_opening_m / 2.
            wait_height = depth + float(lift_m)
            # Extend the straight line from the root aim through the centre of the opening to the WAIT above it.
            wait_from_wall = root_from_wall + (opening_centre - root_from_wall) * wait_height / depth
            row["plate_root_geometry"] = {"source": "specimen_design", "root_gap_mm": gap * 1e3,
                                          "aim_from_square_wall_mm": root_from_wall * 1e3,
                                          "opening_centre_from_square_wall_mm": opening_centre * 1e3,
                                          "wait_from_square_wall_mm": wait_from_wall * 1e3,
                                          "wait_height_mm": wait_height * 1e3}
        cap_3g = (position == "3G" and k in CAP_PASSES_3G
                  and (plate_postures is None or plate_section is not None or plate_after_pass >= 2))
        cap_1g = (position == "1G" and plate_postures is not None and k == PASSES[-1]
                  and (plate_section is not None or plate_after_pass == k - 1))
        fill_3g = position == "3G" and k in FILL_TOE_PASSES_3G and plate_postures is None
        trim_bead = plate_postures is not None and plate_after_pass > 0 and k == plate_after_pass + 1
        if scan_points is None and (trim_bead or fill_3g or (cap_3g and plate_section is None)):
            try:
                scan_points = estimate_points(scan_dir)
            except (OSError, KeyError, ValueError):
                scan_points = np.empty((0, 3))
        measure_end = (trim_bead and position == "1G" and k in (2, 4)
                       and (plate_section is not None or flat_plate_metadata(scan_dir).get("purpose")
                            == f"plate_after_p{k - 1}_correction"))
        if measure_end:
            if plate_section is None:
                estimate = start_registered_plate_estimate(json.loads(
                    (Path(scan_dir) / "hongik_estimate" / "estimate.json").read_text()))
            initial_scan = plate_rescan_initial(estimate, k, plate_initial_scan, correction_scan=scan_dir)
        if posture is not None:
            row["posture_3g"] = posture[1]
        for end in ENDS:
            tcp, aim = pass_target_tcp(scan_dir, k, end, q, correction, relative, detail if k == 1 else design_detail)
            wall = None
            if position == "3G" and k in CENTRED_ROOT_PASSES_3G and nominal_root is None:
                # the 3G root weaves in the groove: centred between the 90 deg face and the bevel root corner
                if root_aim == "gap_centre":
                    centred = to_groove_centre(scan_dir, aim)
                elif root_aim == "wall_nominal":
                    measured, nominal = root_gaps_mm(scan_dir)
                    centred = to_groove_centre(scan_dir, aim, from_bevel_corner_m=(measured - nominal / 2.0) * 1e-3)
                else:
                    centred = to_groove_centre(scan_dir, aim, from_bevel_corner_m=ROOT_AIM_FROM_BEVEL_CORNER_3G_M)
                row["root_aim_3g"] = root_aim
                if centred is not None:
                    aim = np.asarray(centred, float)
                    tcp = tcp_from_aim(aim, q, L)
            if plate_postures is not None and k == 2 and relative == "design_layout":
                end_name = "weld_start" if end == "start" else "weld_end"
                end_quat = states.get(end_name, {}).get("orientation_xyzw", q)
                aim, wall = plate_square_wall_aim(scan_dir, end, aim, end_quat,
                                                 bead_points=scan_points if trim_bead and not measure_end else None, end_inset_m=plate_inset,
                                                 **section_args)
                if wall is not None:
                    if trim := wall.pop("bead_trim", None):
                        row.setdefault("rescan_bead_adjustment", {})[end] = trim
                    row.setdefault("square_wall_aim", {})[end] = wall
                    tcp = tcp_from_aim(aim, q, L)
            if fill_3g:
                aim, info = fill_aim_3g(scan_dir, end, aim, scan_points)
                aim, info = apply_fill_reference(scan_dir, end, aim, info, fill_reference)
                tcp = tcp_from_aim(aim, q, L)
                row.setdefault("fill_aim_3g", {})[end] = info
                if info.get("target_review_required"):
                    row.setdefault("target_review_required", []).append(info["target_review_required"])
            if cap_3g or cap_1g:
                cap_points = np.empty((0, 3)) if plate_section is not None or trim_bead else scan_points
                aim, info = cap_aim_3g(scan_dir, end, aim, cap_points, **section_args)
                if cap_3g:
                    aim, info = apply_cap_reference(scan_dir, end, aim, info, cap_reference, **section_args)
                tcp = tcp_from_aim(aim, q, L)
                row.setdefault("cap_aim_3g" if cap_3g else "cap_aim_1g", {})[end] = info
                if info.get("target_review_required"):
                    row.setdefault("target_review_required", []).append(info["target_review_required"])
            if measure_end:
                design_station = plate_section is not None and position == "1G" and plate_transforms is not None
                if design_station:
                    # The wire station is fixed by the taught START and design length (below): measure there.
                    aim = design_end_station_aim(estimate, end, aim)
                feature = plate_rescan_end_feature(estimate, scan_points, initial_scan, end, k, aim,
                                                   from_design_end=design_station)
                end_pose = states.get("weld_start" if end == "start" else "weld_end", {})
                aim = apply_plate_end_feature(estimate, end, aim, end_pose.get("orientation_xyzw", q),
                                              feature, MAX_ADJUSTMENT_MM)
                if reason := feature.get("target_review_required"):
                    row.setdefault("target_review_required", []).append(reason)
                if k == 2:
                    row.setdefault("rescan_bead_adjustment", {})[end] = feature
                    if wall is not None and not reason:
                        wall["depth_below_opening_mm"] = estimate["groove"]["depth_mm"] - feature["toe_height_mm"]
                        wall["inset_from_square_wall_mm"] = feature["wire_across_mm"]
                        wall["across_shift_mm"] += feature["across_shift_mm"]
                else:
                    row["cap_aim_1g"][end].update(feature)
                    if not reason:
                        row["cap_aim_1g"][end].update(aim_across_mm=feature["centre_across_mm"],
                                                      alignment_source="measured_end_band",
                                                      bead_width_mm=feature["bevel_edge_mm"] - feature["square_edge_mm"])
                tcp = tcp_from_aim(aim, q, L)
            if trim_bead and wall is None and not (measure_end and k == 2):
                if position == "1G" and k == 3:
                    if plate_section is None:
                        estimate = start_registered_plate_estimate(json.loads(
                            (Path(scan_dir) / "hongik_estimate" / "estimate.json").read_text()))
                    design_station = plate_section is not None and plate_transforms is not None
                    if design_station:
                        aim = design_end_station_aim(estimate, end, aim)
                    aim, info = plate_fill_toe_aim(estimate, end, aim, scan_points, MAX_ADJUSTMENT_MM,
                                                   from_design_end=design_station)
                    if reason := info.get("target_review_required"):
                        row.setdefault("target_review_required", []).append(reason)
                else:
                    aim, info = adjust_plate_aim_to_bead(scan_dir, end, aim, scan_points, cap=cap_3g or cap_1g, **section_args)
                tcp = tcp_from_aim(aim, q, L)
                row.setdefault("rescan_bead_adjustment", {})[end] = info
            if plate_section is not None and position == "1G" and plate_transforms is not None:
                # Each pass keeps its wall/bead correction across and above the root.
                # Only its wire station is fixed by the taught START and design length.
                # START / GOAL: one wire radius inside the taught start / the design end (operator 2026-11-29).
                station = PLATE_START_INSET_M if end == "start" else plate_section.length - PLATE_GOAL_INSET_M
                aim = aim + (station - plate_section.scan_coordinates(aim)[0]) * plate_section.scan_axes[:, 0]
                tcp = tcp_from_aim(aim, q, L)
            elif plate_section is not None and plate_section.material_length_m is not None:
                # Keep the rigid design in the START datum. Its working endpoints can
                # only reach as far as the observed overlap, even before the next rescan.
                station = plate_section.scan_coordinates(aim)[0]
                limit = min(plate_section.length, plate_section.material_length_m)
                aim = aim + (np.clip(station, 0., limit) - station) * plate_section.scan_axes[:, 0]
                tcp = tcp_from_aim(aim, q, L)
            base = np.asarray(aim, float)
            pose_quat = q
            if nominal_root is not None:
                station = nominal_root.scan_coordinates(aim)[0]
                aim, base = nominal_root.world([[station, root_from_wall, 0.], [station, wait_from_wall, 0.]])
                end_name = "weld_start" if end == "start" else "weld_end"
                # Approach at the final attitude. The taught waits still supply their IK seeds.
                pose_quat = states.get(end_name, {}).get("orientation_xyzw", q)
                tcp = tcp_from_aim(aim, pose_quat, L)
            elif centre_wait:
                if plate_section is not None:
                    local = plate_section.scan_coordinates(base)
                    local[1] = plate_section.nominal_gap_m / 2.
                    centred = plate_section.world([local])[0]
                else:
                    centred = to_groove_centre(scan_dir, base)
                if centred is not None:
                    base = centred
                    row["wait_over_groove_centre"] = True
            row[end] = (tcp, pose_quat)
            row[f"aim_{end}"] = [float(v) for v in aim]          # the wire tip (rescan_targets moves it)
            row[f"{end}_wait"] = (tcp_from_aim(base + wait_axis * wait_height, pose_quat, L), pose_quat)
            row[f"{end}_weld_wait_aim"] = base + wait_axis * WELD_WAIT_LIFT_M
        for pose_name, wait in ADDITIONAL_POSES:
            end = wait.removesuffix("_wait")
            pose_quat = row[end][1]
            row[pose_name] = (tcp_from_aim(row.pop(f"{end}_weld_wait_aim"), pose_quat, L), pose_quat)
        inset = 0.0 if "square_wall_aim" in row else plate_inset
        if adjustment is not None:
            # one shift per end for its pass end, wait and weld wait: the wait -> end line keeps its direction
            # the 3G cap places its own ends (cap_aim_3g: inside the plate end / past an end defect): no end shift
            cap_ends = position == "3G" and k in CAP_PASSES_3G and "cap_aim_3g" in row
            for name in START_SIDE_POSES + GOAL_SIDE_POSES:
                tcp, quat = row[name]
                end_shift = adjustment["goal_shift_world_m" if name in GOAL_SIDE_POSES else "start_shift_world_m"]
                end_shift = np.zeros(3) if cap_ends else end_shift
                row[name] = (np.asarray(tcp, float) + adjustment["tcp_shift_world_m"] + end_shift, quat)
            for end in ("start", "goal"):
                row[f"aim_{end}"] = [float(v) for v in
                                     np.asarray(row[f"aim_{end}"]) + (0.0 if cap_ends else
                                                                      adjustment[f"{end}_shift_world_m"])]
            row["target_adjustment"] = {"file": adjustment["file"], "note": adjustment["note"],
                                        **{key: adjustment[key].tolist() for key in
                                           ("tcp_shift_world_m", "start_shift_world_m", "goal_shift_world_m")},
                                        "end_inset_m": adjustment["end_inset_m"]}
            inset = adjustment["end_inset_m"]
        if inset:
            if nominal_root is not None:
                shifts = _end_inset_shifts(row["aim_start"], row["aim_goal"], inset)
            else:
                shifts = _end_inset_shifts(row["start"][0], row["goal"][0], inset)
            for end, names in (("start", START_SIDE_POSES), ("goal", GOAL_SIDE_POSES)):
                for name in names:
                    tcp, quat = row[name]
                    row[name] = (np.asarray(tcp) + shifts[end], quat)
                row[f"aim_{end}"] = (np.asarray(row[f"aim_{end}"]) + shifts[end]).tolist()
        # Reference plate touches act on the finished pass geometry, after the root/fill/cap aim rules.
        if plate_offsets is not None:
            for end, names in (("start", START_SIDE_POSES), ("goal", GOAL_SIDE_POSES)):
                local = np.asarray(plate_offsets[end], float)
                if local.shape != (3,) or not np.isfinite(local).all():
                    raise ValueError(f"invalid plate touch offset for {end}")
                shift = detail["frame"].to_world(local)
                for name in names:
                    tcp, quat = row[name]
                    row[name] = (np.asarray(tcp) + shift, quat)
                row[f"aim_{end}"] = aim_from_tcp(*row[end], L).tolist()
        if plate_postures is not None:
            seeds = {}
            for endpoint, name in ENDPOINT_POSES + tuple((n, n) for n, _ in ADDITIONAL_POSES):
                if name in states:
                    state = states[name]
                    if nominal_root is None:
                        tcp, original_quat = row[endpoint]
                        quat = state["orientation_xyzw"]
                        row[endpoint] = (tcp_from_aim(aim_from_tcp(tcp, original_quat, L), quat, L), quat)
                    seeds[endpoint] = (state["names"], state["positions"])
            row["plate_joint_seeds"] = seeds
        normal = wait_axis if plate_section is not None else detail["plate_normal_world"]
        if touch_transform is not None:
            # Apply the same rigid map after the measured wall/bead rules, including the wait poses and axes.
            rotation = touch_transform.rotation
            for name in START_SIDE_POSES + GOAL_SIDE_POSES:
                tcp, quat = row[name]
                row[name] = (touch_transform.apply(tcp), rotate_quat(rotation, quat))
            for end in ENDS:
                row[f"aim_{end}"] = aim_from_tcp(*row[end], L).tolist()
            normal = rotation @ normal
        transverse = plate_weave_direction(row["start"][0], row["goal"][0], normal)
        row["weave_geometry"] = {"reference": "scan_plate_plane", "normal_world": normal.tolist(),
                                 "transverse_vector_world": transverse.tolist()}
        if k == 1 and nominal_root is None:
            # the root pass's start touch probes the groove bottom at the scanned groove centre (scan_weld_cycle)
            from construct_robot.application.kiro_estimate import groove_centre_probe_offset
            offset = groove_centre_probe_offset(scan_dir, k, up=LIFT_AXIS[position])   # its search axis
            if offset is not None:
                if touch_transform is not None:
                    offset = touch_transform.rotation @ offset
                row["start_touch_centre_offset_m"] = [float(v) for v in offset]
        out[k] = row
    return out


def ik_seed(chain, tcp, quat_xyzw, q0, iterations=100):
    """Joint seed for a TCP pose by damped least squares from q0 (chain: ArmChain World -> TCP); the 4-PASS IK
    resolves near it. Raises ValueError when it does not converge (0.1 mm / 0.1 deg)."""
    target_R, target_p = quat_matrix(quat_xyzw), np.asarray(tcp, float)
    q = np.asarray(q0, float).copy()
    for _ in range(iterations):
        p, R = chain.fk(q)
        dR = target_R @ np.asarray(R).T
        e = np.r_[target_p - np.asarray(p), 0.5 * np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0],
                                                            dR[1, 0] - dR[0, 1]])]
        if np.linalg.norm(e) < 1e-8:
            break
        J = chain.jacobian(q)
        q = q + np.linalg.solve(J.T @ J + 1e-6 * np.eye(6), J.T @ e)
    p, R = chain.fk(q)
    dR = target_R @ np.asarray(R).T
    angle = np.degrees(np.arccos(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0)))
    if np.linalg.norm(np.asarray(p) - target_p) > 1e-4 or angle > 0.1:
        raise ValueError("no IK seed for the pass-1 start (pose out of reach from the 3G scan pose)")
    return [float(v) for v in q]


def _pose_doc(tcp, quat):
    return {"position_m": dict(zip("xyz", (float(v) for v in tcp))),
            "orientation_xyzw": dict(zip("xyzw", (float(v) for v in quat)))}


def write_four_pass_teaching(scan_dir, correction, orientations=None, relative="design_layout", out_dir=None,
                             lift_m=WAIT_LIFT_M, position="1G", ik_seed=None, *, resolve_ik_seed=None, passes=PASSES,
                             archive=True, plate_offsets=None, plate_postures=None, plate_after_pass=0, wire_tcp_m=None,
                             plate_transform=None, plate_transforms=None, plate_section=None, plate_initial_scan=None):
    """Write pass_1..4.yaml (+ a copy in the scan's history); returns (folder, targets).
    position "3G": ..._3G folder; ik_seed (names, positions) replaces the 1G orientation seeds (a 3G arm pose).
    resolve_ik_seed(targets) may instead resolve that seed from this exact target snapshot, avoiding a second
    cloud/target computation. It runs before any output files are written."""
    from construct_robot.application.kiro_estimate import check_estimate_length
    check_estimate_length(scan_dir)              # targets from a misread end run past the plate
    orientations = load_pass_orientations(weld_position=position) if orientations is None else orientations
    targets = four_pass_targets(scan_dir, correction, orientations, relative, lift_m, position, passes=passes,
                                plate_offsets=plate_offsets, plate_postures=plate_postures,
                                plate_after_pass=plate_after_pass, wire_tcp_m=wire_tcp_m, plate_transform=plate_transform,
                                plate_transforms=plate_transforms, plate_section=plate_section, plate_initial_scan=plate_initial_scan)
    if resolve_ik_seed is not None:
        if ik_seed is not None:
            raise ValueError("provide ik_seed or resolve_ik_seed, not both")
        ik_seed = resolve_ik_seed(targets)
        if ik_seed is None:
            raise ValueError("IK seed resolver returned no seed")
    folder = Path(out_dir or four_pass_dir(scan_dir, position))
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    for k, row in targets.items():
        touch_transform = plate_transforms[k] if plate_transforms is not None else plate_transform
        poses = {}
        for endpoint, pose_name in ENDPOINT_POSES + tuple((name, name) for name, *_rest in ADDITIONAL_POSES):
            tcp, q = row[endpoint]
            names, positions = ik_seed or row.get("plate_joint_seeds", {}).get(endpoint) or orientations[k]["joints"]
            poses[pose_name] = {
                "planning_group": "right_manipulator",
                "joint_state": {"names": list(names), "positions_rad": [float(v) for v in positions]},
                "tcp_pose_world": _pose_doc(tcp, q),
                "capture_provenance": {"capture_source": "scan_estimate",
                                       "joint_state": "IK seed (pass orientation capture); requires_ik"},
            }
            if plate_postures is not None:
                poses[pose_name]["capture_provenance"].update(plate_joint_path=True, plate_pass=k,
                                                              plate_after_pass=plate_after_pass)
        near_origin, far_origin = "this pass's wire tip of the end", "this pass's start / goal wire tip"
        if row.get("wait_over_groove_centre"):
            near_origin = far_origin = "the groove centre at this pass's end height"
        near_height_mm = lift_m * 1e3
        lift_direction = "World Z" if position == "1G" else "the scanned plate normal (toward the robot)"
        root_geometry = row.get("plate_root_geometry")
        if root_geometry is not None:
            near_origin = far_origin = "the root-height projection of the P1 entry WAIT"
            near_height_mm = root_geometry["wait_height_mm"]
            lift_direction = "along the registered plate normal"
        doc = {"schema": "construct_robot_pass_teaching_v1", "status": "scan_estimate_generated", "timestamp": stamp,
               "pass": int(k), "requires_ik": True, "poses": poses,
               "source_reference": str(Path(scan_dir).expanduser()), "source_reference_kind": "scan_estimate",
               "generated_from": {"scan": str(Path(scan_dir).expanduser()), "relative_model": relative,
                                  "estimate_sha256": hashlib.sha256(
                                      (Path(scan_dir) / "hongik_estimate/estimate.json").read_bytes()).hexdigest(),
                                  "endpoint_adjustments_world_m": (correction or {}).get("endpoint_adjustments_world_m"),
                                  "correction_computed": (correction or {}).get("computed"),
                                  "position_anchor_pass": (correction or {}).get("anchor_pass"),
                                  "reference_set_id": ((correction or {}).get("reference_set") or {}).get("id"),
                                  "calibration_truth_checks": (correction or {}).get("truth_checks"),
                                  "inferred_ends": (correction or {}).get("inferred_ends"),
                                  "anchor_design_m": (correction or {}).get("anchor_design_m"),
                                  "design_layout_m": (correction or {}).get("design_layout_m"),
                                  "calib": ((correction or {}).get("calib") or {}).get("file"),
                                  "weld_position": position,
                                  "orientation": orientations[k]["source"] + (
                                      "" if position == "1G" else " (taught at the standing plate, wrist kept)"
                                      if orientations[k].get("weld_position") == position else
                                      " (carried to the 3G seam: travel / work angles kept)"),
                                  "orientation_captured_for": list(orientations[k]["captured_for"]),
                                  "wait": f"{near_origin} + {near_height_mm:.0f} mm {lift_direction}",
                                  "weld_wait / weld_finish": f"{far_origin} + {WELD_WAIT_LIFT_M * 1e3:.0f} mm "
                                                             f"{lift_direction}, this pass's orientation"}}
        if plate_offsets is not None:
            doc["generated_from"]["plate_touch_offsets_seam_m"] = plate_offsets
        if touch_transform is not None:
            doc["generated_from"]["plate_touch_transform_world"] = touch_transform.record()
            direction = "the touch-registered lift axis"
            for field in ("wait", "weld_wait / weld_finish"):
                value = doc["generated_from"][field]
                doc["generated_from"][field] = value.replace("World Z", direction).replace(
                    "the scanned plate normal (toward the robot)", direction)
        if plate_postures is not None:
            doc["generated_from"]["plate_posture"] = str(plate_postures[k]["source"])
            if orientation_frames := plate_postures[k].get("orientation_frames"):
                if touch_transform is not None:
                    axes = np.asarray(orientation_frames["workpiece_travel_bevel_normal"], float)
                    orientation_frames = {**orientation_frames, "workpiece_travel_bevel_normal":
                                          (axes @ touch_transform.rotation.T).tolist()}
                doc["generated_from"]["plate_orientation_frames"] = orientation_frames
        if wire_tcp_m is not None:
            doc["generated_from"]["wire_tcp_m"] = [float(value) for value in wire_tcp_m]
        if "weave_geometry" in row:
            doc["weave_geometry"] = row["weave_geometry"]
        if root_geometry is not None:
            doc["generated_from"]["plate_root_geometry"] = root_geometry
        if plate_section is not None:
            doc["generated_from"]["plate_section"] = {"source": "specimen_design",
                                                       "root_gap_mm": plate_section.nominal_gap_m * 1e3,
                                                       "thickness_mm": plate_section.nominal_depth_m * 1e3,
                                                       "opening_mm": plate_section.nominal_opening_m * 1e3}
            if plate_section.material_length_m is not None:
                doc["generated_from"]["plate_section"].update(length_registration="weld_start",
                                                              design_length_mm=plate_section.length * 1e3,
                                                              material_length_mm=plate_section.material_length_m * 1e3)
        if plate_section is not None and position == "1G" and plate_transforms is not None:
            doc["generated_from"]["plate_section"].update(
                length_datum="taught_start", end_inset_mm=1000 * PLATE_GOAL_INSET_M, start_inset_mm=1000 * PLATE_START_INSET_M,
                end_inset_source="goal: wire radius; start: the taught start",
                design_length_mm=plate_section.length * 1000, datum_landmarks=plate_section.datum_landmarks)
            if plate_section.top_section is not None:
                doc["generated_from"]["plate_section"]["top_section"] = plate_section.top_section
        if "fill_aim_3g" in row:
            doc["generated_from"]["fill_aim_3g"] = row["fill_aim_3g"]
        if row.get("target_review_required"):
            doc["target_review_required"] = row["target_review_required"]
            doc["status"] = "scan_estimate_review_required"
        if "cap_aim_3g" in row:
            doc["generated_from"]["cap_aim_3g"] = row["cap_aim_3g"]
        if "cap_aim_1g" in row:
            doc["generated_from"]["cap_aim_1g"] = row["cap_aim_1g"]
        if "rescan_bead_adjustment" in row:
            doc["generated_from"]["rescan_bead_adjustment"] = row["rescan_bead_adjustment"]
        if "square_wall_aim" in row:
            doc["generated_from"]["square_wall_aim"] = row["square_wall_aim"]
        if "posture_3g" in row:
            doc["generated_from"]["posture_3g"] = row["posture_3g"]
        if "target_adjustment" in row:
            doc["generated_from"]["target_adjustment"] = row["target_adjustment"]
        atomic_yaml(folder / f"pass_{k}.yaml", doc)
    history = history_dir(scan_dir) / ("four_pass" if position == "1G" else f"four_pass_{position}")
    if archive and history.resolve() != folder.resolve():
        if set(targets) == set(PASSES):
            shutil.rmtree(history, ignore_errors=True)
        history.mkdir(parents=True, exist_ok=True)
        # The result folder also holds this cycle's scans and feedback logs.
        # Teaching history contains only the four teaching files.
        for k in targets:
            shutil.copy2(folder / f"pass_{k}.yaml", history / f"pass_{k}.yaml")
    return folder, targets


def ensure_scan_pass_3g(scan_dir, number):
    return ensure_scan_pass(scan_dir, number, "3G")


def ensure_scan_pass(scan_dir, number, position="1G"):
    """Create only P# when requested. Reuse current edited/touch-corrected YAML.

    This does not fetch a robot model or solve an extra seed IK. Saved joints
    remain seeds (requires_ik); the selected-pass loader solves the actual poses.
    """
    allowed = (1, 2, 3) if position == "3G" else PASSES
    if position not in ("1G", "3G") or number not in allowed:
        raise ValueError(f"{position} pass must be in {allowed}")
    scan_dir = Path(scan_dir).expanduser().resolve()
    estimate = scan_dir / "hongik_estimate/estimate.json"
    estimate_hash = hashlib.sha256(estimate.read_bytes()).hexdigest()
    folder = four_pass_dir(scan_dir, position)
    path = folder / f"pass_{number}.yaml"
    if path.is_file():
        doc = yaml.safe_load(path.read_text()) or {}
        made = doc.get("generated_from") or {}
        same_scan = (made.get("weld_position", "1G") == position and
                     Path(made.get("scan", "")).expanduser().resolve() == scan_dir)
        current = made.get("estimate_sha256") == estimate_hash
        # Preserve pre-migration touch/manual corrections for this estimate.
        legacy_current = (not made.get("estimate_sha256") and path.stat().st_mtime >= estimate.stat().st_mtime)
        if same_scan and (current or legacy_current):
            return folder
        backup = folder / "generation_backup"
        backup.mkdir(exist_ok=True)
        shutil.copy2(path, backup / f"pass_{number}_{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}.yaml")
    if position == "3G":
        adopt_3g_weld_start_orientation(scan_dir)
    write_four_pass_teaching(scan_dir, None, position=position, passes=(number,))
    return folder
