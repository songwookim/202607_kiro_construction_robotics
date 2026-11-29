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


def save_pass_posture(position, name, poses, *, metadata=None, now=None):
    """Save a complete set of Cartesian poses; joint values serve as IK seeds."""
    now = now or datetime.now().astimezone()
    path = posture_directory(position) / f"{name}_{now:%Y%m%d-%H%M%S}.yaml"
    doc = dict(metadata or {}, format_version=1, weld_position=position, saved=now.isoformat(timespec="seconds"))
    doc["states"] = {}
    for state in POSTURE_STATES:
        row = poses[state]
        doc["states"][state] = {
            "planning_group": row["group"],
            "joint_state": {"names": list(row["names"]), "positions_rad": list(row["positions"])},
            "tcp_pose_world": {
                "position_m": dict(zip("xyz", row["position_m"], strict=True)),
                "orientation_xyzw": dict(zip("xyzw", row["orientation_xyzw"], strict=True)),
            },
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_text_writer(path) as stream:
        stream.write(yaml.dump(doc, Dumper=_DUMPER, sort_keys=False))
    return path


# Operator 2026-11-27 "대기점과 나머지도 다 무조건 최신화 앞으로" (H-beam 3G only): a re-taught weld START (I) / END (J) carries the
# states of its end along (the same rigid move: offset and approach turn with it) and, for P1, the P2 of the same task
# (moved by the same displacement, P2 torch kept) - P2 - P1 stays as it was derived. Joints of the moved states are
# IK seeds only (Apply re-solves them).
FOLLOWERS = {"weld_start": ("weld_wait", "weld_start_wait"), "weld_end": ("weld_goal_wait", "weld_finish")}
HBEAM_PREFIX = "hbeam_p"
FOLLOW_POSITIONS = ("3G",)       # operator 2026-11-27: "hbeam 3g에만 해당" - the H-beam 1G postures are not carried


def _qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz)


def _qrot(q, v):
    x, y, z, w = _qmul(_qmul(q, (*v, 0.0)), (-q[0], -q[1], -q[2], q[3]))
    return (x, y, z)


def _pose_of(row):
    tcp = row["tcp_pose_world"]
    return (tuple(float(tcp["position_m"][a]) for a in "xyz"),
            _unit_quaternion(tcp["orientation_xyzw"], "posture state"))


def _set_pose(row, position, orientation):
    row["tcp_pose_world"] = {"position_m": {a: float(v) for a, v in zip("xyz", position)},
                             "orientation_xyzw": {a: float(v) for a, v in zip("xyzw", orientation)}}


def _carry(states, names, old, new, rotate=True):
    """Move states[names] by the rigid change old -> new of their weld end (rotate=False: translation only)."""
    (p0, q0), (p1, q1) = old, new
    turn = _qmul(q1, (-q0[0], -q0[1], -q0[2], q0[3])) if rotate else (0.0, 0.0, 0.0, 1.0)
    moved = []
    for name in names:
        row = states.get(name)
        if not row or "tcp_pose_world" not in row:
            continue
        p, q = _pose_of(row)
        offset = _qrot(turn, tuple(a - b for a, b in zip(p, p0)))
        _set_pose(row, tuple(a + b for a, b in zip(p1, offset)) if rotate
                  else tuple(a + b - c for a, b, c in zip(p, p1, p0)), _qmul(turn, q))
        moved.append(name)
    return moved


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
    previous = (doc.get("states") or {}).get(state)
    old_pose = _pose_of(previous) if previous and "tcp_pose_world" in previous else None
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
    new_pose = _pose_of(doc["states"][state])
    follow = (position in FOLLOW_POSITIONS and name.startswith(HBEAM_PREFIX) and state in FOLLOWERS
              and old_pose is not None)
    if follow:
        moved = _carry(doc["states"], FOLLOWERS[state], old_pose, new_pose)
        if moved:
            doc.setdefault("followed", {})[state] = {"time": now.isoformat(timespec="seconds"), "moved": moved}
    with atomic_text_writer(path) as stream:
        stream.write(yaml.dump(doc, Dumper=_DUMPER, sort_keys=False))
    if follow and name == f"{HBEAM_PREFIX}1":
        _carry_p2(position, path, state, old_pose, new_pose, now)
    return path


def _carry_p2(position, p1_path, state, old, new, now):
    """The H-beam P2 of the task follows its P1's re-taught START / END (translation; the P2 torch is kept). Its file
    shares the P1 session file's stamp (the first such move copies the newest P2), so it is the newest P2."""
    name = f"{HBEAM_PREFIX}2"
    path = posture_directory(position) / f"{name}_{p1_path.stem[len(HBEAM_PREFIX) + 2:]}.yaml"
    if path.is_file():
        doc = yaml.load(path.read_text(), Loader=_LOADER) or {}
    else:
        base = posture_file(position, name)
        if base is None:
            return None
        doc = yaml.load(base.read_text(), Loader=_LOADER) or {}
        doc["derived_from"] = base.name
    names = (state, *FOLLOWERS[state])
    moved = _carry(doc.get("states") or {}, names, old, new, rotate=False)
    if not moved:
        return None
    stamp = now.isoformat(timespec="seconds")
    for moved_state in moved:
        doc.setdefault("taught", {})[moved_state] = stamp
    doc.setdefault("followed", {})[state] = {"time": stamp, "moved": moved, "with": p1_path.name}
    doc["saved"] = stamp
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
    result = {"source": path, "states": states}
    if "bevel_direction_world" in doc:
        result["bevel_direction_world"] = doc["bevel_direction_world"]
    if "hbeam_saved_target" in doc:
        result["hbeam_saved_target"] = doc["hbeam_saved_target"]
    return result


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
