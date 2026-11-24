"""Per-pass torch postures of the multipass tab (3G: root / fill / cap).

A posture file (task folder ``pass_postures/<name>_<stamp>.yaml``) records the taught weld states of a
pass that welded well (orientation + joints). Applying a pass takes only each state's ORIENTATION from it:
the taught positions stay where the operator put them (each pass is taught at its own place), and the
joints are re-solved by MoveIt IK from the stored joints. Nothing here moves the robot.
"""

import copy
from datetime import datetime
import math
import re

import yaml

from construct_robot.io.teaching_yaml import atomic_text_writer

# libyaml when present: the posture file is read and rewritten on every teaching capture after an Apply
_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_DUMPER = getattr(yaml, "CSafeDumper", yaml.SafeDumper)

from construct_robot.application.welding_tasks import task_config_directory

# The weld states whose torch orientation a pass posture sets (robot_start is the parking pose: kept).
POSTURE_STATES = ("weld_wait", "weld_start_wait", "weld_start", "weld_goal_wait", "weld_end", "weld_finish")
# 3G multipass pass -> posture name (file prefix)
POSTURE_NAMES_3G = {1: "root", 2: "fill", 3: "cap"}
# 1G 4-PASS PARAMS pass -> posture name (operator 2026-11-22: the 2026-10-26 afternoon P1-P4 weld postures)
POSTURE_NAMES_1G = {1: "pass1", 2: "pass2", 3: "pass3", 4: "pass4"}


# H-beam (operator 2026-11-22): its own per-pass postures, apart from the specimen ones, in the same task folder
# 1G: P1 only for now (operator 2026-11-23: "나머지 2,3,4는 일단 지워놔")
# 3G: two passes, root (no weave) + cap (operator 2026-11-23: "h beam params 3g는 two pass야")
# 1G: two passes as well (operator 2026-11-23 "h beam 1g도 조건 두 개 일거야. 나머지 없애주고")
HBEAM_PASSES = {"1G": (1, 2), "3G": (1, 2)}
HBEAM_PASS_NAMES = {"3G": {1: "Root", 2: "Cap"}}


def posture_name(position, k, variant=None):
    """Posture name (file prefix) of pass k in the 1G / 3G task (variant "hbeam": the H-beam postures), or None."""
    if variant == "hbeam":
        return f"hbeam_p{int(k)}" if int(k) in HBEAM_PASSES.get(position, ()) else None
    return (POSTURE_NAMES_3G if position == "3G" else POSTURE_NAMES_1G).get(int(k))
# smaller orientation differences are left alone (no IK, no YAML rewrite)
MIN_CHANGE_DEG = 0.05


def posture_directory(position):
    return task_config_directory(position) / "pass_postures"


def _stamp_key(path, name):
    """Time order of ``<name>_<YYYYMMDD-HHMM[SS]>.yaml`` (minute and second stamps compare correctly)."""
    digits = re.sub(r"\D", "", path.stem[len(name) + 1:])
    return digits.ljust(14, "0"), path.name


def posture_file(position, name):
    """Newest ``<name>_*.yaml`` by its time stamp, or None."""
    files = sorted(posture_directory(position).glob(f"{name}_*.yaml"), key=lambda p: _stamp_key(p, name))
    return files[-1] if files else None


def record_posture_state(position, name, state, planning_group, joint_names, positions, tcp, session_file=None,
                         now=None):
    """Store a freshly taught weld state in the pass posture (the next Apply loads its orientation).

    The first capture after an Apply writes a new ``<name>_<stamp>.yaml`` (the newest posture plus this state; older
    files stay as history); later captures pass that file as ``session_file`` and update it. Returns its path.
    """
    if state not in POSTURE_STATES:
        raise ValueError(f"{state} is not a posture state ({', '.join(POSTURE_STATES)})")
    now = now or datetime.now().astimezone()
    if session_file is not None and session_file.is_file():
        path = session_file
        doc = yaml.load(path.read_text(), Loader=_LOADER) or {}
    else:
        base = posture_file(position, name)
        doc = (yaml.load(base.read_text(), Loader=_LOADER) or {}) if base is not None else {"format_version": 1}
        doc["derived_from"] = base.name if base is not None else None
        path = posture_directory(position) / f"{name}_{now:%Y%m%d-%H%M%S}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
    doc["note"] = ("4-PASS PARAMS / 3G MULTIPASS PARAMS Apply P# gives the taught weld states these ORIENTATIONS "
                   "(positions kept, joints by MoveIt IK); the newest <name>_*.yaml is used")
    doc["weld_position"] = position
    doc.setdefault("states", {})[state] = {
        "planning_group": planning_group,
        "joint_state": {"names": list(joint_names), "positions_rad": [float(v) for v in positions]},
        "tcp_pose_world": {
            "position_m": {a: float(getattr(tcp.position, a)) for a in "xyz"},
            "orientation_xyzw": {a: float(getattr(tcp.orientation, a)) for a in "xyzw"},
        },
    }
    doc.setdefault("taught", {})[state] = now.isoformat(timespec="seconds")
    doc["saved"] = now.isoformat(timespec="seconds")
    with atomic_text_writer(path) as stream:
        stream.write(yaml.dump(doc, Dumper=_DUMPER, sort_keys=False))
    return path


def _unit_quaternion(raw, label):
    try:
        q = tuple(float(raw[key]) for key in ("x", "y", "z", "w"))
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"{label}: orientation_xyzw x/y/z/w missing") from None
    norm = math.sqrt(sum(v * v for v in q))
    if not all(math.isfinite(v) for v in q) or not 0.99 < norm < 1.01:
        raise ValueError(f"{label}: orientation is not a unit quaternion")
    return tuple(v / norm for v in q)


def load_pass_posture(position, name):
    """{"source": path, "orientations": {state: (x, y, z, w)}}; ValueError when missing or malformed."""
    path = posture_file(position, name)
    if path is None:
        raise ValueError(f"no {name} posture saved in {posture_directory(position)}")
    doc = yaml.load(path.read_text(), Loader=_LOADER) or {}
    states = doc.get("states") or {}
    orientations = {}
    for state in POSTURE_STATES:
        if state in states:
            orientations[state] = _unit_quaternion(
                (states[state].get("tcp_pose_world") or {}).get("orientation_xyzw"), f"{path.name} {state}")
    if not orientations:
        raise ValueError(f"{path.name} has none of the weld states {', '.join(POSTURE_STATES)}")
    return {"source": path, "orientations": orientations}


def orientation_change_deg(first, second):
    dot = abs(sum(a * b for a, b in zip(first, second)))
    return math.degrees(2.0 * math.acos(min(1.0, dot)))


def posture_targets(taught_poses, posture, min_change_deg=MIN_CHANGE_DEG):
    """IK targets that give the taught states the posture's orientation at their own positions.

    ``taught_poses``: {state: (planning_group, joint_names, positions, tcp Pose)}. Returns
    [(state, planning_group, target Pose, joint_names, seed positions, change_deg)] for the states that
    differ by more than ``min_change_deg``; the stored joints are the IK seed (same arm branch).
    """
    targets = []
    for state in POSTURE_STATES:
        if state not in taught_poses or state not in posture["orientations"]:
            continue
        group, names, positions, tcp = taught_poses[state]
        current = (tcp.orientation.x, tcp.orientation.y, tcp.orientation.z, tcp.orientation.w)
        wanted = posture["orientations"][state]
        change = orientation_change_deg(current, wanted)
        if change <= min_change_deg:
            continue
        target = copy.deepcopy(tcp)
        target.orientation.x, target.orientation.y, target.orientation.z, target.orientation.w = wanted
        targets.append((state, group, target, tuple(names), tuple(positions), change))
    return targets


def load_pass_posture_poses(position, name):
    """{"source", "states": {state: {"group", "names", "positions", "position_m", "orientation_xyzw"}}} of the newest
    posture file - the full taught poses (the H-beam passes restore positions too)."""
    path = posture_file(position, name)
    if path is None:
        raise ValueError(f"no {name} posture saved in {posture_directory(position)}")
    return read_pass_posture_poses(path)


def read_pass_posture_poses(path):
    """Read full teaching from an explicitly selected pass posture."""
    doc = yaml.load(path.read_text(), Loader=_LOADER) or {}
    states = {}
    for state in POSTURE_STATES:
        row = (doc.get("states") or {}).get(state)
        if not row:
            continue
        pose = row.get("tcp_pose_world") or {}
        joints = row.get("joint_state") or {}
        position_m = tuple(float((pose.get("position_m") or {})[a]) for a in "xyz")
        states[state] = {"group": row.get("planning_group", "right_manipulator"),
                         "names": tuple(joints.get("names") or ()),
                         "positions": tuple(float(v) for v in joints.get("positions_rad") or ()),
                         "position_m": position_m,
                         "orientation_xyzw": _unit_quaternion(pose.get("orientation_xyzw"), f"{path.name} {state}")}
    if not states:
        raise ValueError(f"{path.name} has none of the weld states {', '.join(POSTURE_STATES)}")
    return {"source": path, "states": states}


JOINT_LIMIT_RAD = 2.0 * math.pi - 0.01      # RB20 arm joints +-360 deg (a little margin)


MAX_BRANCH_GAP_RAD = math.radians(90.0)     # a whole-turn shift must bring the joint this close to the robot


def branch_shifts(posture_poses, robot_q):
    """{joint name: whole turns} that bring the posture file's joints into the robot's current branch (operator
    2026-11-23: keyboard jogging near the wrist singularity winds J4 / J6 by a turn in opposite directions; a posture
    taught before then is the same TCP one turn away, and MoveIt cannot plan a 400 deg wrist move). One shift per joint
    for ALL states (their relative joints stay as taught), from the states' mean; a joint whose shifted range would
    leave the limits is not shifted. robot_q: {name: rad} of the arm now; None -> no shift.

    Only a robot that is really about a whole turn away is followed: after the shift the joint must be within
    MAX_BRANCH_GAP_RAD of the robot (operator 2026-11-24 13:32: Apply P1 pressed at the 1G scan reference, J4 -113 vs
    the posture's +74 - half a turn, another wrist configuration, not a wound one - took J4 to -282 and MoveIt then
    planned a 330 deg wrist turn / failed)."""
    if not robot_q:
        return {}
    columns = {}
    for row in posture_poses["states"].values():
        for name, value in zip(row.get("names") or (), row.get("positions") or ()):
            columns.setdefault(name, []).append(float(value))
    shifts = {}
    for name, values in columns.items():
        if robot_q.get(name) is None:
            continue
        gap = float(robot_q[name]) - sum(values) / len(values)
        turns = round(gap / (2.0 * math.pi))
        if (turns and abs(gap - turns * 2.0 * math.pi) <= MAX_BRANCH_GAP_RAD
                and all(abs(v + turns * 2.0 * math.pi) <= JOINT_LIMIT_RAD for v in values)):
            shifts[name] = int(turns)
    return shifts


def _shifted(names, positions, shifts):
    return tuple(float(v) + shifts.get(n, 0) * 2.0 * math.pi for n, v in zip(names, positions))


def full_pose_targets(taught_poses, posture_poses, min_change_deg=MIN_CHANGE_DEG, min_move_m=0.0001, shifts=None):
    """IK targets that put the taught states at the posture file's full poses (position + orientation), seeded with the
    file's joints (moved by `shifts` whole turns, see branch_shifts). [(state, group, target Pose, joint_names, seed,
    change_deg, move_mm)] for the states that differ - in pose, or in branch (a taught joint more than half a turn
    from its seed)."""
    from geometry_msgs.msg import Pose
    shifts = shifts or {}
    targets = []
    for state, row in posture_poses["states"].items():
        taught = taught_poses.get(state)
        names = row["names"] or (taught[1] if taught else ())
        seed = _shifted(names, row["positions"], shifts) if row["positions"] else (taught[2] if taught else ())
        if taught is not None:
            _group, taught_names, taught_positions, tcp = taught
            current_q = (tcp.orientation.x, tcp.orientation.y, tcp.orientation.z, tcp.orientation.w)
            current_p = (tcp.position.x, tcp.position.y, tcp.position.z)
            change = orientation_change_deg(current_q, row["orientation_xyzw"])
            move = math.dist(current_p, row["position_m"])
            taught_q = dict(zip(taught_names or (), taught_positions or ()))
            other_branch = any(abs(taught_q[n] - s) > math.pi for n, s in zip(names, seed) if n in taught_q)
            if change <= min_change_deg and move <= min_move_m and not other_branch:
                continue
        else:
            change, move = 180.0, float("inf")
        target = Pose()
        target.position.x, target.position.y, target.position.z = row["position_m"]
        target.orientation.x, target.orientation.y, target.orientation.z, target.orientation.w = row["orientation_xyzw"]
        targets.append((state, row["group"], target, tuple(names), tuple(seed), change, move * 1e3))
    return targets
