"""H-beam weave plane from four taught points (operator 2026-11-23, 1G).

The operator touches I / J across the groove at one place and O / K across it at another (Welding keys I, J, O, K:
weld_start, weld_end, weld_start_wait, weld_goal_wait - used here only as four points). Their plane is the weave
plane of the H-beam passes: the weave runs across the actual seam inside it (as 3G does in the scanned plate plane).
The points are copied into their own file at save time, so re-teaching the real weld places later keeps the plane.
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from construct_robot.io.teaching_yaml import teaching_config_dir

SCHEMA = "construct_robot.hbeam_weave_plane/1"
KEYS = {"I": "weld_start", "J": "weld_end", "O": "weld_start_wait", "K": "weld_goal_wait"}
MAX_OUT_OF_PLANE_MM = 2.0
MIN_SPAN_MM = 5.0


def plane_path(position="1G"):
    return teaching_config_dir() / f"hbeam_weave_plane_{position.lower()}.yaml"


def fit_plane(points):
    """{"normal", "across", "along", "centre", "out_of_plane_mm"} of {"I","J","O","K": xyz m}. across = I->J and
    its partner pair, along = between the pairs; normal = across x along (sign: World +Z side for a lying plane)."""
    P = {k: np.asarray(points[k], float) for k in KEYS}
    # the four may be taught going round (I J O K: K beside I) or pairwise (I J, then O K): pair them so that the
    # two across vectors agree
    pairs = (((P["J"] - P["I"]) + (P["O"] - P["K"]), (P["O"] - P["J"]) + (P["K"] - P["I"])),
             ((P["J"] - P["I"]) + (P["K"] - P["O"]), (P["K"] - P["J"]) + (P["O"] - P["I"])))
    across, along = max(pairs, key=lambda pair: float(np.linalg.norm(pair[0])))
    if min(np.linalg.norm(across), np.linalg.norm(along)) / 2 * 1e3 < MIN_SPAN_MM:
        raise ValueError(f"I-J / I-O must each span at least {MIN_SPAN_MM:g} mm")
    centre = np.mean(list(P.values()), axis=0)
    _u, _s, vt = np.linalg.svd(np.array(list(P.values())) - centre)
    normal = vt[-1]
    if float(normal @ np.cross(across, along)) < 0:
        normal = -normal
    if normal[2] < 0 and abs(normal[2]) > 0.3:
        normal = -normal
    out = max(abs(float((p - centre) @ normal)) * 1e3 for p in P.values())
    if out > MAX_OUT_OF_PLANE_MM:
        raise ValueError(f"the four points are not in one plane ({out:.1f} mm > {MAX_OUT_OF_PLANE_MM:g} mm)")
    unit = lambda v: v / np.linalg.norm(v)
    return {"normal": unit(normal), "across": unit(across), "along": unit(along), "centre": centre,
            "out_of_plane_mm": out}


def save_from_states(state_dir, position="1G", path=None, now=None):
    """Copy the task's I / J / O / K TCP positions into the plane file (the TCP: the wire tip is offset by the same
    tool vector for all four when the attitude is kept, so the plane is the same). Returns (path, fit)."""
    points, times = {}, {}
    for key, state in KEYS.items():
        doc = yaml.safe_load((Path(state_dir) / f"right_manipulator_{state}_state.yaml").read_text()) or {}
        source = (doc.get("capture_provenance") or {}).get("capture_source")
        if source != "measured_joint_fk":
            raise ValueError(f"{key} ({state}) is not a taught point ({source or 'IK / copy'}): teach {key} again")
        points[key] = [float(doc["tcp_pose_world"]["position_m"][a]) for a in "xyz"]
        times[key] = (doc.get("capture_provenance") or {}).get("joint_state_timestamp")
    fit = fit_plane(points)
    path = Path(path or plane_path(position))
    now = now or datetime.now().astimezone()
    path.write_text(yaml.safe_dump({
        "schema": SCHEMA, "welding_position": position, "saved": now.isoformat(timespec="seconds"),
        "points_tcp_world_m": points, "stamps": times, "normal_world": fit["normal"].tolist(),
        "across_world": fit["across"].tolist(), "along_world": fit["along"].tolist(),
        "out_of_plane_mm": round(fit["out_of_plane_mm"], 3)}, sort_keys=False))
    return path, fit


def load_normal(position="1G", path=None):
    """The saved plane normal (np array) or None when there is no plane file."""
    path = Path(path or plane_path(position))
    if not path.is_file():
        return None
    doc = yaml.safe_load(path.read_text()) or {}
    if doc.get("schema") != SCHEMA or doc.get("welding_position") != position:
        raise ValueError(f"{path.name}: not an H-beam {position} weave plane")
    return np.asarray(doc["normal_world"], float)


# operator 2026-11-23: the H-beam 1G cap weaves like a fillet between the floor (flange) and the vertical face,
# covering 10 mm on each from the corner line (the taught I / J)
FILLET_LEGS_MM = {"1G": (10.0, 10.0)}         # (floor, wall)
# operator 2026-11-23 22:15 ("그냥 바닥 위빙할게"): the 1G cap weaves flat on the floor instead - horizontal, across the
# taught I -> J, centred on it (amplitude from the Welding tab). "fillet" brings the floor / wall weave back.
WEAVE_MODE = {"1G": "floor"}


def floor_weave(start, goal, normal=None):
    """+A direction of a flat weave: horizontal and across the seam start -> goal. With the taught plane normal
    the +A side is the floor-toe side of fillet_weave (the same first side as before); without it cross(seam, up)."""
    start, goal = (np.asarray(v, float) for v in (start, goal))
    seam = goal - start
    seam /= np.linalg.norm(seam)
    up = np.array([0.0, 0.0, 1.0])
    floor = np.cross(seam, up)
    if np.linalg.norm(floor) < 1e-6:
        raise ValueError("the seam is vertical: no horizontal weave across it")
    floor /= np.linalg.norm(floor)
    if normal is not None:
        side, _offset, _amplitude = fillet_weave(start, goal, normal, (10.0, 0.0))
        if float(floor @ side) < 0:
            floor = -floor
    return floor


def fillet_weave(start, goal, normal, legs_mm):
    """(+A direction, centre offset [m], amplitude [mm]) of a weave between the floor toe (floor leg from the corner
    line start -> goal, horizontal, on the floor side of the taught plane) and the wall toe (wall leg straight up):
    the weave centre is midway between the toes, +A goes to the floor toe."""
    start, goal, normal = (np.asarray(v, float) for v in (start, goal, normal))
    seam = goal - start
    seam /= np.linalg.norm(seam)
    up = np.array([0.0, 0.0, 1.0]) - seam[2] * seam
    up /= np.linalg.norm(up)
    floor = np.cross(seam, up)                       # horizontal, across the seam
    across = np.cross(normal, seam)                  # in the taught plane, across the seam
    if float(across @ up) > 0:
        across = -across                             # the plane's downhill direction leads to the floor toe
    if float(floor @ across) < 0:
        floor = -floor
    floor_leg, wall_leg = (float(v) * 1e-3 for v in legs_mm)
    span = floor_leg * floor - wall_leg * up         # wall toe -> floor toe
    return span / np.linalg.norm(span), (floor_leg * floor + wall_leg * up) / 2, float(np.linalg.norm(span) / 2 * 1e3)
