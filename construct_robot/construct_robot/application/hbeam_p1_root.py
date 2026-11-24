"""Build and check a wire seat on the measured bevel-side root edge."""

from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation


def root_contact_pieces(measured):
    return [measured["section_planes"][face]["part_id"] for face in ("bevel", "floor")]


def corner_targets(result, measured, angles, direction, wire, waits=None):
    from hongik_scan_ros import lab_hbeam_touch

    scan = lab_hbeam_touch.scan_points(result, "bevel_root")
    ends = direction["travel"].split("->")
    if sorted(ends) != ["E", "S"]:
        raise ValueError("P1 루트의 시작점과 끝점 방향을 확인할 수 없습니다.")
    part_ids = root_contact_pieces(measured)
    entries = {}
    increments = (0, -1, 1, -2, 2, -4, 4, -8, 8, -16, 16, -24, 24)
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
