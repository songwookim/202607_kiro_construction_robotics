"""Build a wire seat and approach from the measured 1G groove."""

from itertools import product

import numpy as np

from construct_robot.core.scan_reference import quat_matrix


OPENING_WAIT_LIFT_M = .005
ROOT_APPROACH_SPEED_M_S = .002
# Pivot toward the bevel around the wire tip. The nozzle and bracket need the most
# room along the column. Restore the taught GOAL attitude in the last 3% of the seam.
ROOT_TILT_STATIONS = (0., .145, .49, .97, 1.)
ROOT_TILT_DEG = (3.75, 4.5, 5.5, 5.5, 0.)
ROOT_START_STOP_SHORT_M = .0005


def wire_pivot_axis(start, goal, wire, sections):
    """Orient the seam axis so a positive turn moves the torch body toward the bevel."""
    along = (goal[:3, 3] + goal[:3, :3] @ wire) - (start[:3, 3] + start[:3, :3] @ wire)
    bevel = np.mean(sections[:, 0] - sections[:, 3], axis=0)
    direction = np.cross(along, -(start[:3, :3] @ wire)) @ bevel
    if not np.isfinite(direction) or abs(direction) < 1e-9:
        raise ValueError("1G P1 용접선과 베벨 방향으로 토치 기울임을 정할 수 없습니다.")
    return np.sign(direction) * along / np.linalg.norm(along)


def pivot_about_wire(pose, wire, axis, angle_deg):
    """Turn the torch about its wire tip while keeping the tip fixed in World."""
    half_angle = np.deg2rad(angle_deg) / 2.
    xyz = np.sin(half_angle) * axis
    rotation = quat_matrix((*xyz, np.cos(half_angle)))
    tilted = pose.copy()
    tilted[:3, :3] = rotation @ pose[:3, :3]
    tilted[:3, 3] += (pose[:3, :3] - tilted[:3, :3]) @ wire
    return tilted


def groove_sections(measured):
    """The open section from bevel lip, through both root corners, to the column wall."""
    rows = measured["sections"]
    if len(rows) < 2:
        raise ValueError("1G P1 접근에 홈 양끝의 단면이 필요합니다.")
    lip, bevel_root, square_root = (
        np.array([row[name] for row in rows], dtype=float)
        for name in ("groove_top_m", "bevel_root_m", "square_root_m")
    )
    along = np.asarray(measured["centerline"]["u"], dtype=float)
    normal = np.asarray(measured["centerline"]["n"], dtype=float)
    if not np.isfinite([along, normal]).all() or min(np.linalg.norm(along), np.linalg.norm(normal)) < 1e-9:
        raise ValueError("1G 홈의 진행 방향과 개구부 법선을 확인할 수 없습니다.")
    along = along / np.linalg.norm(along)
    normal = normal - (normal @ along) * along
    if np.linalg.norm(normal) < 1e-9:
        raise ValueError("1G 홈의 진행 방향과 개구부 법선을 확인할 수 없습니다.")
    normal /= np.linalg.norm(normal)
    depth = (lip - square_root) @ normal
    square_lip = square_root + depth[:, None] * normal
    sections = np.stack((lip, bevel_root, square_root, square_lip), axis=1)
    centres = (lip + square_lip) / 2
    if not np.isfinite(sections).all() or min(depth) <= 0 or np.any(np.diff(centres @ along) <= 0):
        raise ValueError("1G 홈 단면의 깊이와 진행 방향을 확인하세요.")
    return sections, along, normal


def wait_above_opening(target, wire, sections, along, normal):
    """Keep the root attitude and put the wire at opening centre at the target's station."""
    tip = target[:3, 3] + target[:3, :3] @ wire
    centres = (sections[:, 0] + sections[:, 3]) / 2
    station = (tip - centres[0]) @ along
    opening = np.array([np.interp(station, (centres - centres[0]) @ along, axis) for axis in centres.T])
    # Extrapolate along the joint for the tiny end seating offset outside a sampled section.
    opening += ((tip - opening) @ along) * along
    wait = target.copy()
    wait[:3, 3] += opening + OPENING_WAIT_LIFT_M * normal - tip
    return wait


def root_contact_pieces(measured):
    return [measured["section_planes"][face]["part_id"] for face in ("bevel", "floor")]


def corner_targets(result, measured, angles, direction, wire, waits=None, *, keep_attitude=False):
    from hongik_scan_ros import lab_hbeam_touch
    from scipy.spatial.transform import Rotation

    scan = lab_hbeam_touch.scan_points(result, "bevel_root")
    ends = direction["travel"].split("->")
    if sorted(ends) != ["E", "S"]:
        raise ValueError("P1 루트의 시작점과 끝점 방향을 확인할 수 없습니다.")
    part_ids = root_contact_pieces(measured)
    entries = {}
    increments = (0,) if keep_attitude else (0, -1, 1, -2, 2, -4, 4, -8, 8, -16, 16, -24, 24)
    offsets = sorted(product(increments, repeat=2), key=lambda pair: (sum(x * x for x in pair), abs(pair[1])))
    for node, end in zip(("start", "goal"), ends):
        index = scan["ends"].index(end)
        plane = scan["seat"]["planes"][index]
        taught = angles[node]
        tangent = np.cross(plane["inward"], taught[:, 2])
        norm = np.linalg.norm(tangent)
        if norm <= 1e-9:
            raise ValueError("P1 교시 와이어 방향이 용접선과 평행합니다.")
        tangent /= norm
        candidates = []
        for work, travel in offsets:
            rotvec = np.deg2rad(work) * plane["inward"] + np.deg2rad(travel) * tangent
            R = Rotation.from_rotvec(rotvec).as_matrix() @ taught
            if np.any(plane["faces"] @ R[:, 2] >= 0.0):
                continue
            centre = lab_hbeam_touch.wire_points(scan, index, R[:, 2])
            T = np.eye(4)
            T[:3, :3] = R
            T[:3, 3] = centre - R @ wire
            candidates.append((T, float(np.linalg.norm([work, travel]))))
        if not candidates:
            if keep_attitude:
                raise ValueError(f"P1 {node.upper()}의 저장된 용접자세로는 와이어가 베벨과 루트 바닥 사이에 진입할 수 없습니다.")
            raise ValueError(f"P1 {node}에서 베벨면과 루트 바닥에 들어가는 와이어 방향을 찾을 수 없습니다.")
        entries[node] = dict(point=scan["points_m"][index], poses=candidates, end=end, pieces=part_ids,
                             radius_mm=1000 * scan["seat"]["wire_radius_m"],
                             wait_from_tcp=None if waits is None else waits[node])
    return entries


def checked_root_pose(corner, correction, tool, pieces, travel, tolerance, *, taught_wait=False):
    """Find the closest taught orientation with the wire at the root and the rest of the tool clear."""
    from scan_core.weld_clearance import tool_roles
    from scan_l0 import transit_plan

    sweep_frame = np.eye(4)
    if taught_wait:
        wait_offset = -corner["wait_from_tcp"][:3, 3]
        travel = float(np.linalg.norm(wait_offset))
        if travel <= 0.0:
            raise ValueError("교시 WAIT 위치와 용접 TCP를 구분할 수 없습니다.")
        # The transit check sweeps along -Z. Align that axis with the taught translation.
        z_axis = wait_offset / travel
        reference = np.eye(3)[np.argmin(np.abs(z_axis))]
        x_axis = np.cross(reference, z_axis)
        x_axis /= np.linalg.norm(x_axis)
        sweep_frame[:3, :3] = np.column_stack((x_axis, np.cross(z_axis, x_axis), z_axis))
    axes = sweep_frame[:3, :3]
    roles = tool_roles(tool)
    bodies = [transit_plan.tool_parts(body.V @ axes, body.E) for _, body in roles.roles()]
    wire = transit_plan.tool_parts(roles.wire.V @ axes, roles.wire.E)
    expected = set(corner["pieces"])
    if not expected or not expected <= {piece["id"] for piece in pieces}:
        raise ValueError("P1 루트의 베벨판과 바닥판을 충돌 장면에서 찾을 수 없습니다.")

    for optical_pose, turn_deg in corner["poses"]:
        pose = correction @ optical_pose
        sweep_pose = pose @ sweep_frame
        if any(transit_plan.contact_intervals(sweep_pose, body, pieces, travel) for body in bodies):
            continue
        contacts = transit_plan.contact_intervals(sweep_pose, wire, pieces, travel)
        if all(contact["id"] in expected and contact["hi"] <= tolerance for contact in contacts):
            return pose, turn_deg
    raise ValueError("P1 모서리까지 와이어가 들어갈 수 있는 방향을 찾지 못했습니다.")


def wire_position(T_tcp, wire_mm):
    return T_tcp[:3, 3] + T_tcp[:3, 2] * (wire_mm / 1000.0)
