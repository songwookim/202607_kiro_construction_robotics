"""3G touch correction of the root pass (P1) after a scan (operator 2026-11-09): the real wire finds the groove.

At each end (goal first, then start) the wire goes TOUCH_WAIT_LIFT_M above the predicted end, searches the root floor
(down the scanned plate normal ~World -Y, slow), lifts a little, searches the 90 deg face sideways (toward the wall,
~World -X, slow), and the pass
end becomes: floor height, wire centre WALL_TO_WIRE_CENTRE_M from the wall, along the seam unchanged. A contact
before the expected floor (not inside the groove) or no contact within the bounds stops everything (no pass change).

Only P1's pass file (the 3G four-pass folder of the scan) is rewritten - its previous copy kept in touch_backup/ -
and loaded into Welding · 3G and applied (Load Selected Pass, operator 2026-11-12). No arc: fresh welder feedback must confirm ARC OFF
and no wire feed. A sequence row (Build, then Execute) so STOP / Fastech / preflight are the Sequence Builder's own.
"""

import copy
from datetime import datetime
import json
import math
from pathlib import Path

import numpy as np
import yaml

from construct_robot.core.cartesian_path_common import pose_is_valid

STEP_TYPE = "groove_touch_3g"
UP_3G = np.array([0.0, 1.0, 0.0])            # World +Y toward the robot = out of the standing plate (fallback)
PASS = 1
SEARCH_SPEED_M_S = 0.0005                     # floor and wall searches (as the start touch)
APPROACH_SPEED_M_S = 0.010                    # weld wait -> wait inside the groove (touch-guarded)
TRANSFER_SPEED_M_S = 0.020                    # goal weld finish -> start weld wait, 100 mm off the plate
WAIT_LIFT_M = 0.005                           # the pass waits: 5 mm above the floor (as scan_four_pass)
WELD_WAIT_LIFT_M = 0.100
# The touches start this far above the predicted floor (7 mm: 3 mm inside the 10 mm groove), and a floor contact
# more than FLOOR_EARLY_M above the prediction is not the floor. 2026-11-12: at one scan the touched floor lay 0.7 ..
# 3.4 mm above the predicted floor (19:18 goal end: 3.38 mm, refused at the old 3 mm) - the wire stick-out changes
# with the torch cable between the scan pose and the weld pose. Was: the pass wait (5 mm) and 2 / 3 mm.
TOUCH_WAIT_LIFT_M = 0.007
FLOOR_EARLY_M = 0.0055
FLOOR_OVERTRAVEL_M = 0.003                    # floor search ends this far below the predicted floor
# P2 / P3 (operator 2026-11-12 20:2x): the "floor" is the previous bead, whose height is not the design layout's -
# the search goes further down
LATER_FLOOR_OVERTRAVEL_M = 0.005
# The wall search runs this far above the touched floor. 2026-11-12 18:2x (start end, same spot): 1 mm above the
# floor the wall read 2.2 mm farther than 2.5 / 4.5 mm above it (those two agreed within 0.16 mm) - 2.5 mm (was 1 mm).
WALL_SEARCH_LIFT_M = 0.0025
WALL_SEARCH_MAX_M = 0.0055                    # no wall within this sideways travel: stop (2.5 mm aim + 3 mm bound)
WIRE_RADIUS_M = 0.0006                        # 1.2 mm wire
# The wall contact's wire centre lies this far off the wall: 2026-11-12 touches with the 3G torch (about 23 deg
# tilt) read 0.55 mm (the 0.6 mm radius minus the tilted tip's corner).
WALL_CONTACT_RADIUS_M = 0.00055
# Operator 2026-11-12: the root aims at the 90 deg face + half the NOMINAL root gap (5 mm; the tolerance is smaller
# than the sensed gap's error) - as scan_four_pass root_aim "wall_nominal". Was 1.5 mm (operator 2026-11-09).
WALL_TO_WIRE_CENTRE_M = 0.0025
MAX_CORRECTION_M = 0.003                      # larger sideways change than this vs the scan: stop
MAX_HEIGHT_CORRECTION_M = FLOOR_EARLY_M       # height: the floor window (the wire stick-out moves it, see above)
WALL_DIRECTION_MAX_DEG = 25.0                 # the wall must lie toward World -X (operator, 3G specimen)
ENDS = (("goal", "weld_end", "weld_goal_wait", "weld_finish"),
        ("start", "weld_start", "weld_start_wait", "weld_wait"))


def _pose_xyz(doc):
    return np.array([float(doc["position_m"][a]) for a in "xyz"])


def _unit(v):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    if not math.isfinite(n) or n < 1e-9:
        raise ValueError("degenerate direction")
    return v / n


def plate_up(estimate):
    """The scanned plate normal turned toward the robot (World +Y): the floor search / wait axis, parallel to the
    90 deg face (scan_four_pass.lift_axis)."""
    n = _unit(estimate["n_plate"])
    return n if float(n @ UP_3G) >= 0.0 else -n


def wall_direction(estimate):
    """Unit World direction from the bevel side toward the 90 deg face, across the seam and perpendicular to the
    floor search (so the sideways search keeps its height). ValueError unless it points toward World -X."""
    u, n = _unit(estimate["u"]), _unit(estimate["n_plate"])
    up = plate_up(estimate)
    w = np.cross(n, u)
    toward_wall = w * (1.0 if int(estimate.get("bevel_sign_w", -1)) < 0 else -1.0)
    lateral = toward_wall - (toward_wall @ up) * up
    lateral = _unit(lateral - (lateral @ u) * u)
    angle = math.degrees(math.acos(max(-1.0, min(1.0, float(lateral @ np.array([-1.0, 0.0, 0.0]))))))
    if angle > WALL_DIRECTION_MAX_DEG:
        raise ValueError(f"the wall lies {angle:.0f} deg away from World -X in this scan (limit "
                         f"{WALL_DIRECTION_MAX_DEG:.0f} deg): not the 3G specimen this touch is made for")
    return lateral


def load_pass(folder, k=PASS):
    """(pass doc, estimate dict, scan dir) of a 3G four-pass folder."""
    folder = Path(folder)
    doc = yaml.safe_load((folder / f"pass_{k}.yaml").read_text())
    made = doc.get("generated_from") or {}
    if made.get("weld_position") != "3G":
        raise ValueError(f"{folder.name}: not a 3G four-pass result")
    scan = Path(made["scan"]).expanduser()
    estimate = json.loads((scan / "hongik_estimate" / "estimate.json").read_text())
    return doc, estimate, scan


def build_step(folder, velocity_scale, k=PASS):
    """The sequence row (no motion): pass k's poses of the folder, the wall direction and the bounds; for k > 1 also
    P1's ends of the same folder (the wall-side probe: P1 aims at the wall + WALL_TO_WIRE_CENTRE_M)."""
    doc, estimate, scan = load_pass(folder, k)
    lateral = wall_direction(estimate)
    poses = {}
    for name in ("weld_wait", "weld_start_wait", "weld_start", "weld_finish", "weld_goal_wait", "weld_end"):
        entry = doc["poses"][name]
        poses[name] = {"xyz": _pose_xyz(entry["tcp_pose_world"]).tolist(),
                       "quat": [float(entry["tcp_pose_world"]["orientation_xyzw"][a]) for a in "xyzw"],
                       "joint_names": list(entry["joint_state"]["names"]),
                       "positions": [float(v) for v in entry["joint_state"]["positions_rad"]]}
    reference = None
    if int(k) != 1:
        # Selected-only 3G loading normally creates no P1. The wall-side touch
        # is the one operation that needs it; generate this dependency here.
        from construct_robot.application.scan_four_pass import ensure_scan_pass_3g
        if not (Path(folder) / "pass_1.yaml").is_file():
            ensure_scan_pass_3g(scan, 1)
        root, _estimate, _scan = load_pass(folder, 1)
        reference = {end: _pose_xyz(root["poses"][name]["tcp_pose_world"]).tolist()
                     for end, name in (("start", "weld_start"), ("goal", "weld_end"))}
    return {"type": STEP_TYPE, "pass": int(k), "folder": str(Path(folder)), "scan": str(scan),
            "wall_side_reference": reference,
            "planning_group": "right_manipulator", "poses": poses, "wall_direction_world": lateral.tolist(),
            "up_world": plate_up(estimate).tolist(),
            "velocity_scale": max(0.01, min(1.0, float(velocity_scale))), "touch_guard": True,
            "duration": 0.0, "parallel_slot": 1}


def corrected_end(nominal, floor_contact, wall_contact, lateral, up=UP_3G):
    """The pass end TCP from the touches: floor height (along `up`, the plate normal), wire centre WALL_TO_WIRE_CENTRE_M from the
    wall (the wall contact is the wire surface: centre WALL_CONTACT_RADIUS_M off it), along the seam as scanned.
    Returns (tcp, height change, sideways change toward the wall); ValueError beyond MAX_CORRECTION_M sideways /
    MAX_HEIGHT_CORRECTION_M in height."""
    nominal, floor_contact, wall_contact = (np.asarray(v, float) for v in (nominal, floor_contact, wall_contact))
    up = _unit(up)
    dz = float((floor_contact - nominal) @ up)
    wall = float((wall_contact - nominal) @ lateral)
    side = wall - (WALL_TO_WIRE_CENTRE_M - WALL_CONTACT_RADIUS_M)
    if abs(dz) > MAX_HEIGHT_CORRECTION_M or abs(side) > MAX_CORRECTION_M:
        raise ValueError(f"touch correction {side * 1e3:+.2f} mm sideways / {dz * 1e3:+.2f} mm height exceeds "
                         f"±{MAX_CORRECTION_M * 1e3:g} / ±{MAX_HEIGHT_CORRECTION_M * 1e3:g} mm vs the scan")
    return nominal + up * dz + lateral * side, dz, side


def write_corrected_pass(folder, results, k=PASS, stamp=None, up=UP_3G):
    """Rewrite pass_k.yaml with the touched ends (waits / weld wait / finish above them as scan_four_pass does);
    the previous file goes to touch_backup/. results: {"start" | "goal": {"tcp", ...}}."""
    folder = Path(folder)
    path = folder / f"pass_{k}.yaml"
    stamp = stamp or datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    backup = folder / "touch_backup"
    backup.mkdir(exist_ok=True)
    text = path.read_text()
    (backup / f"pass_{k}_before_touch_{stamp}.yaml").write_text(text)
    doc = yaml.safe_load(text)
    for end, target, wait, far in ENDS:
        tcp = np.asarray(results[end]["tcp"], float)
        for name, lift in ((target, 0.0), (wait, WAIT_LIFT_M), (far, WELD_WAIT_LIFT_M)):
            position = doc["poses"][name]["tcp_pose_world"]["position_m"]
            for a, v in zip("xyz", tcp + _unit(up) * lift):
                position[a] = float(v)
    doc["generated_from"]["touch_correction"] = {
        "stamp": stamp, "pass": int(k), "wall_to_wire_centre_m": WALL_TO_WIRE_CENTRE_M,
        "wire_radius_m": WIRE_RADIUS_M, "wall_contact_radius_m": WALL_CONTACT_RADIUS_M,
        "wall_search_lift_m": WALL_SEARCH_LIFT_M, "previous": str(backup / f"pass_{k}_before_touch_{stamp}.yaml"),
        **{end: {key: [float(v) for v in value] if isinstance(value, (list, tuple, np.ndarray)) else
                 value if isinstance(value, bool) else float(value)
                 for key, value in r.items()} for end, r in results.items()}}
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


def _pose_msg(xyz, quat):
    from geometry_msgs.msg import Pose
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = (float(v) for v in xyz)
    pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = (float(v) for v in quat)
    return pose


def _xyz(pose):
    return np.array([pose.position.x, pose.position.y, pose.position.z], float)


def run(host, step, execute_requested):
    """Sequence worker. Plan: check the folder / geometry and plan the first move (RViz). Execute: the touches, then
    the pass file rewritten, loaded and applied (Load Selected Pass). Returns (success, message).

    P1: floor (root) at the pass end, 2.5 mm up, the 90 deg face sideways -> end = floor height, wall + 2.5 mm.
    P2 / P3 (operator 2026-11-12 20:2x): the wall-side probe first - the pass end moved across to P1's place (wall +
    2.5 mm by the scan): its surface (the bead below), 2.5 mm up, the wall; the wall found vs the scan's wall shifts
    the pass sideways (no wall within the search - a filled groove - keeps it as scanned). Then the surface under the
    pass end itself gives its height. End = that height, the pass's own place + the wall shift."""
    from construct_robot.application.scan_start_touch import guarded_move, touch_ready_error
    node = host.node
    poses = step["poses"]
    lateral = np.asarray(step["wall_direction_world"], float)
    up = _unit(step.get("up_world", UP_3G))
    quat = poses["weld_start"]["quat"]
    group, scale = step["planning_group"], float(step["velocity_scale"])
    k = int(step.get("pass", PASS))
    reference = step.get("wall_side_reference")
    if k != 1 and not reference:
        return False, f"3G touch correction P{k}: no P1 wall-side reference in the row; build it again"
    first = poses["weld_finish"]
    move_first = {"type": "named_pose", "pose_name": "weld_finish", "pose_label": f"3G touch · P{k} goal weld finish",
                  "planning_group": group, "joint_names": tuple(first["joint_names"]),
                  "positions": tuple(first["positions"]), "tcp_pose": _pose_msg(first["xyz"], first["quat"]),
                  "resolve_target_tcp_ik": True, "velocity_scale": scale, "tcp_speed_m_s": 0.0,
                  "touch_guard": True, "continue_after_touch": False}
    if not execute_requested:
        try:
            load_pass(step["folder"], step["pass"])
        except (OSError, KeyError, ValueError, yaml.YAMLError) as error:
            return False, f"3G touch correction: {error}"
        ok, text = node.run_sequence_named_pose(move_first, False)
        return ok, f"3G touch correction planned (no motion) · first move: {text}"
    if host.sequence_stop_requested:
        return False, "3G touch correction canceled before motion"
    not_ready = touch_ready_error(host)
    if not_ready:
        return False, f"3G touch correction: {not_ready}"

    def line(points, speed, kind, guard=True, continue_after_touch=False, initial=False):
        current = node._current_tcp_pose(group)
        if current is None or not pose_is_valid(current):
            raise RuntimeError(f"{kind}: no valid measured TCP")
        motion = {"planning_group": group, "interpolation_step": 0.001, "velocity_scale": scale,
                  "tcp_speed_m_s": speed, "points": tuple([copy.deepcopy(current)] + list(points)),
                  "path_kind": kind, "touch_guard": guard, "continue_after_touch": continue_after_touch,
                  "accept_initial_touch": False, "allow_initial_touch_motion": initial,
                  "collision_checking": True, "reuse_approved_plan": False}
        node.touch_guard_edge_pose = None
        if guard:
            return guarded_move(host, motion)
        return node.run_sequence_cartesian_motion(motion, True)

    def touched():
        return node.touch_guard_triggered.is_set()

    def search(target, kind, required=True):
        ok, text = line((target,), SEARCH_SPEED_M_S, kind, continue_after_touch=True)
        edge = getattr(node, "touch_guard_edge_pose", None)
        if not ok or host.sequence_stop_requested:
            raise RuntimeError(f"{kind} stopped: {text}")
        if not required and not touched():
            return None                                   # searched the whole bound, nothing there
        if (not touched() or not node.touch_guard_stop_complete.is_set() or not node.touch_guard_stop_success
                or edge is None or not pose_is_valid(edge)):
            raise RuntimeError(f"{kind}: no confirmed contact within the bounded search")
        return _xyz(edge)

    def lift_to(xyz, kind, speed=APPROACH_SPEED_M_S):
        """Unguarded move that may start on the work (after a contact); must end off it."""
        ok, text = line((at(xyz),), speed, kind, guard=False, initial=True)
        if not ok or host.sequence_stop_requested:
            raise RuntimeError(f"{kind} stopped: {text}")
        if node.node_touch_input_states.get("right") is not False:
            raise RuntimeError(f"{kind}: still touching ({text})")

    def floor_at(point, end, what, overtravel):
        surface = search(at(point - up * overtravel), f"3G touch · {end} {what} search")
        dz = float((surface - point) @ up)
        if dz > FLOOR_EARLY_M:
            raise RuntimeError(f"3G touch · {end}: contact {dz * 1e3:.2f} mm above the predicted {what} - not the "
                               "groove (bevel / plate?); stopped")
        return surface

    def touch_later_end(end, nominal):
        """P2 / P3: wall-side probe (surface, wall) -> sideways shift; then the surface under the pass end."""
        ref = np.asarray(reference[end], float)
        probe = nominal + lateral * float((ref - nominal) @ lateral)
        approach(probe + up * TOUCH_WAIT_LIFT_M, f"3G touch · {end} wall-side wait")
        surface = floor_at(probe, end, "wall-side surface", LATER_FLOOR_OVERTRAVEL_M)
        lifted = surface + up * WALL_SEARCH_LIFT_M
        lift_to(lifted, f"3G touch · {end} lift off the surface", SEARCH_SPEED_M_S)
        wall = search(at(lifted + lateral * WALL_SEARCH_MAX_M), f"3G touch · {end} wall search", required=False)
        if wall is not None:
            side = float((wall - probe) @ lateral) - (WALL_TO_WIRE_CENTRE_M - WALL_CONTACT_RADIUS_M)
            if abs(side) > MAX_CORRECTION_M:
                raise RuntimeError(f"3G touch · {end}: the wall is {side * 1e3:+.2f} mm off the scan's (limit "
                                   f"±{MAX_CORRECTION_M * 1e3:g} mm); stopped")
            lift_to(wall - lateral * 0.001, f"3G touch · {end} off the wall", SEARCH_SPEED_M_S)
        else:
            side = 0.0                                    # filled groove: no wall to touch, sideways as scanned
        lift_to(_xyz(node._current_tcp_pose(group)) + up * TOUCH_WAIT_LIFT_M, f"3G touch · {end} up")
        place = nominal + lateral * side
        approach(place + up * TOUCH_WAIT_LIFT_M, f"3G touch · {end} wait")
        floor = floor_at(place, end, "pass surface", LATER_FLOOR_OVERTRAVEL_M)
        dz = float((floor - nominal) @ up)
        if abs(dz) > MAX_HEIGHT_CORRECTION_M:
            raise RuntimeError(f"3G touch · {end}: height {dz * 1e3:+.2f} mm vs the scan exceeds "
                               f"±{MAX_HEIGHT_CORRECTION_M * 1e3:g} mm; stopped")
        tcp = nominal + up * dz + lateral * side
        lift_to(tcp + up * WAIT_LIFT_M, f"3G touch · {end} new wait")
        return {"tcp": tcp.tolist(), "nominal": nominal.tolist(), "floor_contact": floor.tolist(),
                "wall_side_surface": surface.tolist(), "wall_found": wall is not None,
                **({"wall_contact": wall.tolist()} if wall is not None else {}),
                "height_change_m": dz, "sideways_toward_wall_m": side}

    def at(xyz):
        return _pose_msg(xyz, quat)

    def approach(wait_xyz, kind):
        ok, text = line((at(wait_xyz),), APPROACH_SPEED_M_S, kind)
        if touched():
            raise RuntimeError(f"{kind}: contact before the wait inside the groove (not where the groove should "
                               "be); stopped")
        if not ok or host.sequence_stop_requested:
            raise RuntimeError(f"{kind} stopped: {text}")
        if node.node_touch_input_states.get("right") is not False:
            raise RuntimeError(f"{kind}: touch input not LOW at the wait")

    def touch_end(end, target_name, wait_name):
        nominal = np.asarray(poses[target_name]["xyz"], float)
        if k != 1:
            return touch_later_end(end, nominal)
        approach(nominal + up * TOUCH_WAIT_LIFT_M, f"3G touch · {end} wait")
        floor = search(at(nominal - up * FLOOR_OVERTRAVEL_M), f"3G touch · {end} floor search")
        dz = float((floor - nominal) @ up)
        if dz > FLOOR_EARLY_M:
            raise RuntimeError(f"3G touch · {end}: contact {dz * 1e3:.2f} mm above the predicted floor - not the "
                               "root floor (bevel / plate?); stopped")
        ok, text = line((at(floor + up * WALL_SEARCH_LIFT_M),), SEARCH_SPEED_M_S,
                        f"3G touch · {end} lift off the floor", guard=False, initial=True)
        if not ok or node.node_touch_input_states.get("right") is not False:
            raise RuntimeError(f"3G touch · {end}: still touching after the lift ({text})")
        lifted = floor + up * WALL_SEARCH_LIFT_M
        wall = search(at(lifted + lateral * WALL_SEARCH_MAX_M), f"3G touch · {end} wall search")
        tcp, dz, side = corrected_end(nominal, floor, wall, lateral, up)
        # off the wall straight to the new wait (5 mm above the corrected end)
        ok, text = line((at(tcp + up * WAIT_LIFT_M),), APPROACH_SPEED_M_S, f"3G touch · {end} new wait",
                        guard=False, initial=True)
        if not ok or host.sequence_stop_requested:
            raise RuntimeError(f"3G touch · {end} back to the wait stopped: {text}")
        return {"tcp": tcp.tolist(), "nominal": nominal.tolist(), "floor_contact": floor.tolist(),
                "wall_contact": wall.tolist(), "height_change_m": dz, "sideways_toward_wall_m": side}

    results, message, success = {}, "3G touch correction failed", False
    try:
        ok, text = host.node.run_sequence_named_pose(move_first, True)
        if not ok or touched() or host.sequence_stop_requested:
            raise RuntimeError(f"move to P{k} goal weld finish stopped: {text}")
        ok, text = host._set_fastech_output_sync(0, True)
        if not ok:
            raise RuntimeError(f"touch enable failed: {text}")
        if not host._interruptible_wait(.1) or host.sequence_stop_requested:
            raise RuntimeError("stopped while enabling the touch sensor")
        if node.node_touch_input_states.get("right") is not False:
            raise RuntimeError("touch input must be LOW before the touches")
        results["goal"] = touch_end("goal", "weld_end", "weld_goal_wait")
        goal_far = np.asarray(results["goal"]["tcp"]) + up * WELD_WAIT_LIFT_M
        ok, text = line((at(goal_far),), APPROACH_SPEED_M_S, "3G touch · goal retreat", guard=False, initial=True)
        if not ok or host.sequence_stop_requested:
            raise RuntimeError(f"goal retreat stopped: {text}")
        ok, text = line((at(poses["weld_wait"]["xyz"]),), TRANSFER_SPEED_M_S, "3G touch · to the start weld wait")
        if touched() or not ok or host.sequence_stop_requested:
            raise RuntimeError(f"transfer to the start weld wait stopped: {text}")
        results["start"] = touch_end("start", "weld_start", "weld_start_wait")
        start_far = np.asarray(results["start"]["tcp"]) + up * WELD_WAIT_LIFT_M
        ok, text = line((at(start_far),), APPROACH_SPEED_M_S, "3G touch · start retreat", guard=False, initial=True)
        if not ok or host.sequence_stop_requested:
            raise RuntimeError(f"start retreat stopped: {text}")
        success = True
    except Exception as error:
        message = str(error)
    finally:
        # operator 2026-11-12: the touch sensor stays ON afterwards (DO0 ON is also where a weld scenario leaves it;
        # its own touch_output_off turns it off before ARC). No arc runs here.
        try:
            kept, text = host._set_fastech_output_sync(0, True)
        except Exception as error:
            kept, text = False, str(error)
        if not kept:
            success, message = False, f"touch output ON (keep) failed: {text}"
    if not success or host.sequence_stop_requested:
        return False, f"3G touch correction: {message} · P{k} unchanged"
    try:
        path = write_corrected_pass(step["folder"], results, step["pass"], up=up)
    except (OSError, KeyError, ValueError, yaml.YAMLError) as error:
        return False, f"3G touch correction: touches done but P{k} not written: {error}"
    summary = " · ".join(f"{end} {r['sideways_toward_wall_m'] * 1e3:+.2f} mm toward the wall"
                         f"{'' if r.get('wall_found', True) else ' (no wall: as scanned)'} / "
                         f"{r['height_change_m'] * 1e3:+.2f} mm height" for end, r in
                         (("start", results["start"]), ("goal", results["goal"])))

    def load():
        if getattr(host, "welding_position", "1G") == "3G":
            if not host.load_scan_pass_3g(step["folder"], int(step["pass"])):
                host.error(f"3G touch correction · P{k} written but did not load: Load Selected Pass")
                return
            host.log(f"3G touch correction · P{step['pass']} written, loaded and applied to Welding · 3G "
                     "(Load Selected Pass done; next: Build Weld Scenario)")
        else:
            host.log(f"3G touch correction · P{k} written; select Welding · 3G, then 3 P# 불러오기")
    host.post(load)
    return True, f"3G touch correction · P{k} {summary} (wire centre {WALL_TO_WIRE_CENTRE_M * 1e3:g} mm from the " \
                 f"wall) → {path}"
