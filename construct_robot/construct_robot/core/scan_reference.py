"""Correct Hongik-estimated pass endpoints with a measured root-pass reference (pure math, no ROS).

Positions are compared at the wire tip (aim point), not at the TCP: the TCP sits L = tcp_to_aim behind the wire tip
along the torch axis, so two TCPs with different torch orientations differ by up to L even for the same aim point
(Hongik's root pass is tilted ~42 deg; an operator's measured torch may be vertical).

    aim = tcp + L * z_tcp          tcp = aim - L * z_tcp          (z_tcp = torch axis toward the work)

The offsets (reference aim - estimated aim) are expressed in the seam frame of the estimate they were measured on
(u = S -> E, n = plate normal, w = n x u, as Hongik's section frame), one per end (start / goal), so the same
correction can be applied to the passes of this estimate and carried to a later estimate of the same setup.
If the execution keeps the reference torch orientation, the pass-1 TCPs reproduce the measured TCPs exactly, and a
wrong stick-out cancels (it is in both the reference conversion and the execution conversion).
"""

from dataclasses import dataclass
import math

import numpy as np

ENDS = ("start", "goal")
WORLD_BEVEL_DIRECTIONS = ("-X", "+X")


def world_bevel_axis(direction):
    if direction not in WORLD_BEVEL_DIRECTIONS:
        raise ValueError("베벨 방향을 World -X 또는 +X로 선택하세요.")
    return np.array([-1.0 if direction == "-X" else 1.0, 0.0, 0.0])


def unit(v):
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    if n <= 0.0 or not math.isfinite(n):
        raise ValueError("zero / invalid vector")
    return v / n


def torch_axis(quat_xyzw):
    """z axis of a TCP quaternion (x, y, z, w) = the torch axis toward the work."""
    x, y, z, w = (float(v) for v in quat_xyzw)
    q = math.sqrt(x * x + y * y + z * z + w * w)
    if q < 1e-9:
        raise ValueError("zero quaternion")
    x, y, z, w = x / q, y / q, z / q, w / q
    return np.array([2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)])


def quat_matrix(quat_xyzw):
    x, y, z, w = (float(v) for v in quat_xyzw)
    q = math.sqrt(x * x + y * y + z * z + w * w)
    if q < 1e-9:
        raise ValueError("zero quaternion")
    x, y, z, w = x / q, y / q, z / q, w / q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def wire_tip_vector(quat_xyzw, L):
    """World vector TCP -> wire tip. L: a length along the torch axis (z), or a TCP-frame 3-vector (calibrated)."""
    if np.ndim(L) == 0:
        return float(L) * torch_axis(quat_xyzw)
    return quat_matrix(quat_xyzw) @ np.asarray(L, float).reshape(3)


def aim_from_tcp(tcp, quat_xyzw, L):
    return np.asarray(tcp, float) + wire_tip_vector(quat_xyzw, L)


def tcp_from_aim(aim, quat_xyzw, L):
    return np.asarray(aim, float) - wire_tip_vector(quat_xyzw, L)


def plate_weave_direction(start, goal, plate_normal):
    """Unit World direction across the actual seam and inside the scanned plate plane, independent of tool roll."""
    direction = unit(np.asarray(goal, float) - np.asarray(start, float))
    normal = unit(plate_normal)
    return unit(np.cross(normal, direction))


@dataclass(frozen=True)
class SeamFrame:
    u: np.ndarray       # along the seam, S -> E
    w: np.ndarray       # lateral, n x u (+ = left looking S -> E)
    n: np.ndarray       # plate normal (torch side)

    @classmethod
    def from_estimate(cls, u, n_plate):
        u = unit(u)
        n = np.asarray(n_plate, float)
        n = unit(n - float(n @ u) * u)        # exactly orthogonal to u
        # the torch side of a lying (1G) plate is up; a standing (3G) plate's normal is horizontal (z ~ 0, either
        # sign), there the estimate's own sign (toward the sensor) is kept
        if abs(n[2]) > 0.5 and n[2] < 0.0:
            n = -n
        return cls(u=u, w=unit(np.cross(n, u)), n=n)

    def to_local(self, v):
        v = np.asarray(v, float)
        return np.array([v @ self.u, v @ self.w, v @ self.n])

    def to_world(self, local):
        a, b, c = (float(x) for x in local)
        return a * self.u + b * self.w + c * self.n


@dataclass(frozen=True)
class PlateTouchTransform:
    """Rigid scan-to-touch correction, expressed in seam coordinates or World."""

    rotation: np.ndarray
    translation: np.ndarray

    @classmethod
    def from_record(cls, record):
        rotation = np.asarray((record or {}).get("rotation"), float)
        translation = np.asarray((record or {}).get("translation_m"), float)
        if (rotation.shape != (3, 3) or translation.shape != (3,) or not np.isfinite(translation).all()
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8, rtol=0.)
                or np.linalg.det(rotation) <= 0.):
            raise ValueError("저장된 4점 보정의 회전 또는 이동이 유효하지 않습니다.")
        return cls(rotation, translation)

    def record(self):
        return {"rotation": self.rotation.tolist(), "translation_m": self.translation.tolist()}

    def apply(self, points):
        return np.asarray(points) @ self.rotation.T + self.translation

    def in_world(self, frame, origin):
        axes = np.column_stack((frame.u, frame.w, frame.n))
        rotation = axes @ self.rotation @ axes.T
        return PlateTouchTransform(rotation, origin - rotation @ origin + axes @ self.translation)

    def rotated_frame(self, frame):
        return SeamFrame(*(self.rotation @ axis for axis in (frame.u, frame.w, frame.n)))


def torch_angles(quat_xyzw, frame: SeamFrame, travel_sign=1.0, bevel_sign_w=1):
    """(travel, work) [deg] of a torch in the seam frame, Hongik's (AWS A3.0) definitions (kiro_plan._angles):
    travel = asin(a . d), d = the travel direction (+ push / - drag); work = atan2(a . b, -a . n), b = toward the bevel
    face (bevel_sign_w: +1 bevel plate on +w = left looking S -> E, -1 on the right)."""
    a = torch_axis(quat_xyzw)
    d = frame.u * float(travel_sign)
    b = frame.w * (1.0 if int(bevel_sign_w) >= 0 else -1.0)
    travel = math.degrees(math.asin(max(-1.0, min(1.0, float(a @ d)))))
    work = math.degrees(math.atan2(float(a @ b), float(-a @ frame.n)))
    return travel, work


def reference_offsets(reference, pass1, frame: SeamFrame, L):
    """reference: {end: (tcp xyz, quat xyzw)} measured; pass1: {"aim_start", "aim_goal"} estimated aim points.
    Returns {end: {"world_m", "seam_m" (along, lateral, normal), "reference_aim_m"}}."""
    out = {}
    for end in ENDS:
        tcp, quat = reference[end]
        ref_aim = aim_from_tcp(tcp, quat, L)
        delta = ref_aim - np.asarray(pass1[f"aim_{end}"], float)
        out[end] = {"world_m": delta, "seam_m": frame.to_local(delta), "reference_aim_m": ref_aim}
    return out


def corrected_aim(aim, end, seam_offsets, frame: SeamFrame):
    """aim + the end's offset (stored in seam coordinates) expressed in this estimate's seam frame."""
    return np.asarray(aim, float) + frame.to_world(seam_offsets[end])


def offset_report(offsets):
    """Operator text: per end the world and seam-frame offsets [mm], and the start / goal disagreement."""
    lines = []
    for end in ENDS:
        w = offsets[end]["world_m"] * 1e3
        s = offsets[end]["seam_m"] * 1e3
        lines.append(f"{end}: world ({w[0]:+.1f}, {w[1]:+.1f}, {w[2]:+.1f}) mm = along {s[0]:+.1f} / lateral {s[1]:+.1f} "
                     f"/ normal {s[2]:+.1f} mm, |{np.linalg.norm(w):.1f}| mm")
    diff = (offsets["goal"]["seam_m"] - offsets["start"]["seam_m"]) * 1e3
    lines.append(f"goal - start: along {diff[0]:+.1f} / lateral {diff[1]:+.1f} / normal {diff[2]:+.1f} mm "
                 "(lateral / normal: seam direction error; along: end position / length difference)")
    return lines


def _frame_matrix(u, n):
    n = unit(n)
    u = unit(np.asarray(u, float) - float(np.asarray(u, float) @ n) * n)
    return np.c_[u, np.cross(n, u), n]


def seam_rotation(reference, current):
    """World rotation that carries the specimen from the `reference` seam frame to the `current` one (both with u,
    n; u's sign follows the scan direction, so it is aligned to the reference first). Returns (R 3x3, angle deg)."""
    u_ref, n_ref = np.asarray(reference["u"], float), np.asarray(reference["n"], float)
    u_now, n_now = np.asarray(current["u"], float), np.asarray(current["n"], float)
    if u_now @ u_ref < 0.0:
        u_now = -u_now
    R = _frame_matrix(u_now, n_now) @ _frame_matrix(u_ref, n_ref).T
    angle = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))
    return R, angle


def rotate_quat(R, quat_xyzw):
    """quat_xyzw of R @ (the rotation of quat_xyzw)."""
    q = matrix_quat(np.asarray(R, float) @ quat_matrix(quat_xyzw))
    return q if float(q @ np.asarray(quat_xyzw, float)) >= 0.0 else -q


def map_torch_orientation(quat_xyzw, mapping, *, keep_roll=False):
    """Transfer the torch axis through a seam-frame map and recover a right-handed tool orientation."""
    Q = quat_matrix(quat_xyzw)
    z = unit(mapping @ Q[:, 2])
    x = Q[:, 0] if keep_roll else mapping @ Q[:, 0]
    x = x - float(x @ z) * z
    if np.linalg.norm(x) < 1e-9:
        x = np.cross(Q[:, 1], z)
    x = unit(x)
    return matrix_quat(np.c_[x, np.cross(z, x), z])


def matrix_quat(M):
    """quat_xyzw of a rotation matrix (Shepperd: the largest of w, x, y, z first - exact near 180 deg as well)."""
    M = np.asarray(M, float)
    trace = M[0, 0] + M[1, 1] + M[2, 2]
    i = int(np.argmax([trace, M[0, 0], M[1, 1], M[2, 2]]))
    if i == 0:
        r = np.sqrt(1.0 + trace) * 2.0
        q = [(M[2, 1] - M[1, 2]) / r, (M[0, 2] - M[2, 0]) / r, (M[1, 0] - M[0, 1]) / r, 0.25 * r]
    elif i == 1:
        r = np.sqrt(1.0 + M[0, 0] - M[1, 1] - M[2, 2]) * 2.0
        q = [0.25 * r, (M[0, 1] + M[1, 0]) / r, (M[0, 2] + M[2, 0]) / r, (M[2, 1] - M[1, 2]) / r]
    elif i == 2:
        r = np.sqrt(1.0 + M[1, 1] - M[0, 0] - M[2, 2]) * 2.0
        q = [(M[0, 1] + M[1, 0]) / r, 0.25 * r, (M[1, 2] + M[2, 1]) / r, (M[0, 2] - M[2, 0]) / r]
    else:
        r = np.sqrt(1.0 + M[2, 2] - M[0, 0] - M[1, 1]) * 2.0
        q = [(M[0, 2] + M[2, 0]) / r, (M[1, 2] + M[2, 1]) / r, 0.25 * r, (M[1, 0] - M[0, 1]) / r]
    q = np.asarray(q, float)
    return q / np.linalg.norm(q)
