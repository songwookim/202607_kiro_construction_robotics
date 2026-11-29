"""Plan local 1G P1 motion in the touch-registered fixture geometry."""

import math
import xml.etree.ElementTree as ET

import numpy as np

from construct_robot.application.hbeam_p1_root import (
    ROOT_START_STOP_SHORT_M, groove_sections, wait_above_opening,
)
from construct_robot.application.hbeam_pass_arrival import NODES, tcp
from construct_robot.application.scan_start_touch import START_TOUCH


SCHEMA = "construct_robot.hongik_hbeam_root_approach/2"      # /2: overhead approach (2026-11-28)
CONTACT_EPS_M = 1e-6


def _wire_tip(pose, wire):
    return pose[:3, 3] + pose[:3, :3] @ wire


def _offset(pose, vector):
    result = pose.copy()
    result[:3, 3] += vector
    return result


def _distinct(poses):
    result = []
    for pose in poses:
        if not result or not np.allclose(pose, result[-1], rtol=0., atol=1e-8):
            result.append(pose)
    return result


class FixtureClearance:
    """Check the swept URDF tool components against the registered convex pieces."""

    def __init__(self, tool_hulls, pieces):
        self.tool_hulls = tool_hulls
        self.pieces = tuple(pieces)
        self.lower = np.array([vertices.min(axis=0) for _, vertices in self.pieces])
        self.upper = np.array([vertices.max(axis=0) for _, vertices in self.pieces])

    def segment(self, start, end, *, wire_contact=None, ignore=frozenset()):
        """(gap m, tool link, piece) of the closest tool component to the pieces over the move; `ignore` = pieces
        accepted in contact at the weld target (skipped for every tool link)."""
        from scan_l0.capture_standoff import hull_distance

        start_r, end_r = start[:3, :3], end[:3, :3]
        angle = math.acos(np.clip((np.trace(start_r.T @ end_r) - 1.) * .5, -1., 1.))
        best = (math.inf, "", "")
        for link, is_wire, vertices in self.tool_hulls:
            swept = np.vstack((vertices @ start_r.T + start[:3, 3], vertices @ end_r.T + end[:3, 3]))
            # For linear translation and SLERP, the departure from the chord is
            # bounded by the second derivative of each vertex's rotation.
            arc = float(np.linalg.norm(vertices, axis=1).max()) * angle**2 / 8.
            gap = np.maximum(0., np.maximum(self.lower - swept.max(axis=0), swept.min(axis=0) - self.upper))
            box_bound = np.linalg.norm(gap, axis=1) - arc
            for index in np.argsort(box_bound):
                if box_bound[index] >= best[0]:
                    break
                label, solid = self.pieces[index]
                if (is_wire and label == wire_contact) or label in ignore:
                    continue
                gap = float(hull_distance(swept, solid)) - arc
                if gap < best[0]:
                    best = (gap, link, label)
                if gap <= CONTACT_EPS_M:
                    return best
        return best


def _tool_hulls(robot, tcp_frame, wire):
    from scan_core.weld_clearance import tool_body_from_urdf, tool_roles
    from scan_l0.transit_plan import tool_parts
    from construct_robot.application.hongik_hbeam_development import _require_live_wire

    _require_live_wire(ET.fromstring(robot), wire, CONTACT_EPS_M)
    body = tool_body_from_urdf(robot, tcp_frame)
    wire_link = tool_roles(body).process_links[-1]
    hulls = []
    for index, link in enumerate(body.links):
        faces = body.F[body.face_link == index]
        edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
        vertices, local_edges = np.unique(edges, return_inverse=True)
        parts = tool_parts(body.V[vertices], local_edges.reshape(-1, 2))
        for component in range(parts.n_parts):
            hulls.append((link, link == wire_link, parts.Vh[parts.vpart == component]))
    return hulls


def _clearance_record(result):
    gap, link, piece = result
    return dict(clearance_mm=1000. * gap, tool_link=link, piece=piece)


MAX_ACCEPTED_CONTACTS = 3
STATION_TOLERANCE_M = .001     # a transfer pose "at the target's station": wire tip within this along the joint
# operator 2026-11-28 "위에서 아래로": the torch reaches each end from overhead - this high above the target, then
# straight down. Tried in order; the first whose transfer is clear is used.
OVERHEAD_HEIGHTS_M = (.100, .150, .060)
# the last move into the target's station (along the joint) that may touch the accepted target contacts
STATION_ENTRY_M = .005


def _overhead(outer, goal, above_target, wire, along, up, height):
    """outer -> weld attitude at outer's wire tip -> `height` above the target, STATION_ENTRY_M short of its station
    on outer's side -> above the target -> down to the opening height (above_target)."""
    aligned = goal.copy()
    aligned[:3, 3] = _wire_tip(outer, wire) - goal[:3, :3] @ wire
    high = _offset(goal, height * up)
    side = 1. if (_wire_tip(outer, wire) - _wire_tip(goal, wire)) @ along >= 0. else -1.
    entry = _offset(high, side * STATION_ENTRY_M * along)
    return _distinct((outer, aligned, entry, high, above_target))


def _endpoint(clearance, states, end, goal, wire, sections, along, up, across, floor, noncontact,
              accept_target_contact=True):
    # the goal end leaves straight up and goes on to the FINISH (not back down to the taught goal WAIT)
    anchor = "robot_start" if end == "start" else "weld_finish"
    outer = tcp(states[anchor])
    wire_floor = None if noncontact else floor
    target_gap = clearance.segment(goal, goal, wire_contact=wire_floor)
    record = dict(anchor=anchor, nominal=goal.tolist(), endpoint=_clearance_record(target_gap))
    # operator 2026-11-28 "정답값이 맞으니까 그냥 하게해": the taught / registered weld pose is right; a modelled
    # piece it already touches (the column flange next to the 1G START, tight in reality too) is accepted for the
    # final descent and the touch search only. The transfer from outside stays checked against every piece.
    accepted = []
    while target_gap[0] <= CONTACT_EPS_M:
        if not accept_target_contact or len(accepted) >= MAX_ACCEPTED_CONTACTS:
            return dict(record, blocked_at="target", witness=_clearance_record(target_gap))
        accepted.append(_clearance_record(target_gap))
        target_gap = clearance.segment(goal, goal, wire_contact=wire_floor,
                                       ignore=frozenset(row["piece"] for row in accepted))
    ignore = frozenset(row["piece"] for row in accepted)
    if accepted:
        record["accepted_contacts"] = accepted

    opening = wait_above_opening(goal, wire, sections, along, up)
    if noncontact:
        opening = _offset(opening, max(0., (goal[:3, 3] - opening[:3, 3]) @ up) * up)
    above_target = _offset(goal, ((opening[:3, 3] - goal[:3, 3]) @ up) * up)
    near = goal if noncontact else _offset(goal, ROOT_START_STOP_SHORT_M * up)
    descent = clearance.segment(above_target, near, ignore=ignore)
    closing = descent if noncontact else clearance.segment(near, goal, wire_contact=floor, ignore=ignore)
    gap = min(descent, closing)
    if gap[0] <= CONTACT_EPS_M:
        return dict(record, blocked_at="descent", witness=_clearance_record(gap))

    target_tip = _wire_tip(goal, wire)

    def near_station(pose, tolerance):
        return (abs((_wire_tip(pose, wire) - target_tip) @ along) <= tolerance
                and np.allclose(pose[:3, :3], goal[:3, :3], rtol=0., atol=1e-6))

    def transfer_gap(a, b):
        # the accepted target contacts only on the last STATION_ENTRY_M into the target's station and over the
        # descent there, in the weld attitude; every other move is checked against every piece
        at = (near_station(a, STATION_ENTRY_M + STATION_TOLERANCE_M) and near_station(b, STATION_TOLERANCE_M))
        return clearance.segment(a, b, ignore=ignore if at else frozenset())

    for height in OVERHEAD_HEIGHTS_M:
        transit = _overhead(outer, goal, above_target, wire, along, up, max(height, (above_target[:3, 3] - goal[:3, 3]) @ up))
        transit_gap = min(transfer_gap(a, b) for a, b in zip(transit, transit[1:]))
        if transit_gap[0] > CONTACT_EPS_M:
            record["overhead_height_m"] = height
            break
    else:
        return dict(record, blocked_at="transfer", witness=_clearance_record(transit_gap))

    probe_depth = 0.
    if not noncontact:
        # The wire may touch the backing only during Traverse. The nozzle,
        # bracket, and every side wall must remain clear over the search.
        low, high = ROOT_START_STOP_SHORT_M, float(START_TOUCH["max_descent_m"])
        if clearance.segment(near, _offset(near, -high * up), wire_contact=floor, ignore=ignore)[0] > CONTACT_EPS_M:
            low = high
        while high - low > .0001:
            trial = (low + high) * .5
            test = clearance.segment(near, _offset(near, -trial * up), wire_contact=floor, ignore=ignore)
            if test[0] > CONTACT_EPS_M:
                low = trial
            else:
                high = trial
        probe_depth = low
    return dict(record, transit=[pose.tolist() for pose in transit], opening=opening.tolist(),
                near=near.tolist(), probe_depth_m=probe_depth,
                clearance=_clearance_record(min(gap, target_gap, transit_gap)))


def plan(scan, fit, states, wire, robot, *, lift_m=0., noncontact=False):
    """Resolve the approach at each physical end, without changing the weld recipe."""
    from scipy.spatial import ConvexHull

    sections, along, up = groove_sections(scan.measured)
    transform = scan.world_from_base @ np.asarray(fit["base_from_scan"])
    rotation, origin = transform[:3, :3], transform[:3, 3]
    if candidate := scan.estimate.get("touch_candidate"):
        origin = origin + rotation @ np.asarray(candidate["translation_m"])
    sections = sections @ rotation.T + origin
    along, up = rotation @ along, rotation @ up
    across = np.mean(sections[:, 2] - sections[:, 1], axis=0)
    across -= (across @ along) * along + (across @ up) * up
    if not np.isfinite(across).all() or np.linalg.norm(across) < 1e-6:
        raise ValueError("홈에서 베벨과 기둥 방향을 확인할 수 없습니다.")
    across /= np.linalg.norm(across)
    floor = scan.measured["section_planes"]["floor"]["part_id"]
    pieces = []
    for piece in scan.measured["fitted_scene"]:
        vertices = np.asarray(piece["V"], dtype=float)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4 or not np.isfinite(vertices).all():
            raise ValueError(f"형강 충돌 형상 오류 · {piece['id']}")
        pieces.append((piece["id"], vertices @ rotation.T + origin))
    required = {scan.measured["section_planes"][face]["part_id"] for face in ("floor", "square", "bevel")}
    if not required <= {name for name, _ in pieces}:
        raise ValueError("정합된 베벨·기둥면·루트 바닥 형상이 있어야 합니다.")
    clearance = FixtureClearance(_tool_hulls(robot, scan.request["tcp_frame"], wire), pieces)
    routes = {end: _endpoint(clearance, states, end, _offset(tcp(states[name]), lift_m * up),
                             wire, sections, along, up, across, floor, noncontact)
              for end, name in NODES.items()}
    obstacles = {route["witness"]["piece"] for route in routes.values() if "witness" in route}
    obstacles |= {row["piece"] for route in routes.values() for row in route.get("accepted_contacts", ())}
    return dict(schema=SCHEMA, noncontact=noncontact, normal_world=up.tolist(), routes=routes,
                sections_world_m=sections.tolist(),
                obstacles={name: vertices[ConvexHull(vertices).simplices][:, [0, 1, 1, 2, 2, 0]].reshape(-1, 3).tolist()
                           for name, vertices in pieces if name in obstacles})


def accepted_contacts_note(document):
    """'' or the operator note for the target contacts the plan accepted."""
    parts = [f"{end.upper()} {row['tool_link']} / {row['piece']}" for end, route in document["routes"].items()
             for row in route.get("accepted_contacts", ())]
    return ("1G P1 목표 자세에서 닿는 형상 허용 (최종 하강·탐색 구간만) · " + ", ".join(parts)) if parts else ""


def require_routes(document):
    for end, row in document["routes"].items():
        if "blocked_at" in row:
            witness = row["witness"]
            raise ValueError(f"1G P1 {end.upper()} 접근 차단 · {row['blocked_at']} · "
                             f"{witness['tool_link']} / {witness['piece']}")
    return document["routes"]
