import math
import copy

from geometry_msgs.msg import Pose
from moveit_msgs.msg import Constraints, JointConstraint, MotionPlanRequest, OrientationConstraint, PositionConstraint
from shape_msgs.msg import SolidPrimitive


PLANNING_GROUP_TIPS = {
    "left_manipulator": "left_manipulator_ee_point",
    "right_manipulator": "right_manipulator_ee_point",
}


def tip_link_for_group(planning_group: str) -> str:
    """Return the configured TCP link for a supported MoveIt group."""
    try:
        return PLANNING_GROUP_TIPS[planning_group]
    except KeyError as error:
        supported = ", ".join(sorted(PLANNING_GROUP_TIPS))
        raise ValueError(
            f"Unsupported planning group '{planning_group}'; expected {supported}"
        ) from error


def named_joint_motion_request(group, names, positions, velocity_scale, *, attempts=5, planning_time=5.0):
    """MoveIt's joint-space target for a taught GUI pose."""
    request = MotionPlanRequest()
    request.group_name = group
    request.num_planning_attempts = attempts
    request.allowed_planning_time = planning_time
    request.start_state.is_diff = True
    request.max_velocity_scaling_factor = velocity_scale
    request.max_acceleration_scaling_factor = velocity_scale
    constraints = Constraints()
    for name, position in zip(names, positions):
        constraints.joint_constraints.append(JointConstraint(
            joint_name=name, position=float(position),
            tolerance_above=.001, tolerance_below=.001, weight=1.0,
        ))
    request.goal_constraints.append(constraints)
    return request


def pose_is_valid(pose: Pose) -> bool:
    """Check that a pose is finite and has a non-zero quaternion."""
    values = (
        pose.position.x,
        pose.position.y,
        pose.position.z,
        pose.orientation.x,
        pose.orientation.y,
        pose.orientation.z,
        pose.orientation.w,
    )
    if not all(math.isfinite(value) for value in values):
        return False
    quaternion_norm_squared = sum(value * value for value in values[3:])
    return quaternion_norm_squared > 1e-12


def _normalize_vector(vector):
    # Weave generation calls this five times per output waypoint, so the
    # generator expressions this used to build (one for the sum, one for the
    # result tuple) were 22% of the time to generate a weave path.  The
    # 3- and 4-element cases are unrolled; both still divide by ``norm``
    # rather than multiplying by its reciprocal, so results are unchanged
    # bit for bit.
    length = len(vector)
    if length == 3:
        x, y, z = vector
        norm = math.sqrt(x * x + y * y + z * z)
        if norm < 1e-12:
            raise ValueError("Cannot normalize a zero-length vector")
        return (x / norm, y / norm, z / norm)
    if length == 4:
        x, y, z, w = vector
        norm = math.sqrt(x * x + y * y + z * z + w * w)
        if norm < 1e-12:
            raise ValueError("Cannot normalize a zero-length vector")
        return (x / norm, y / norm, z / norm, w / norm)
    norm = math.sqrt(sum(value * value for value in vector))
    if norm < 1e-12:
        raise ValueError("Cannot normalize a zero-length vector")
    return tuple(value / norm for value in vector)


def _quaternion_rotate(quaternion, vector):
    x = quaternion.x
    y = quaternion.y
    z = quaternion.z
    w = quaternion.w
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-12:
        raise ValueError("Cannot rotate with a zero quaternion")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    q_vector = (x, y, z)
    cross_1 = (
        q_vector[1] * vector[2] - q_vector[2] * vector[1],
        q_vector[2] * vector[0] - q_vector[0] * vector[2],
        q_vector[0] * vector[1] - q_vector[1] * vector[0],
    )
    cross_2 = (
        q_vector[1] * cross_1[2] - q_vector[2] * cross_1[1],
        q_vector[2] * cross_1[0] - q_vector[0] * cross_1[2],
        q_vector[0] * cross_1[1] - q_vector[1] * cross_1[0],
    )
    return tuple(
        vector[index]
        + 2.0 * (w * cross_1[index] + cross_2[index])
        for index in range(3)
    )


def _quaternion_from_axes(x_axis, y_axis, z_axis):
    """Return XYZW quaternion for a rotation matrix stored by columns."""
    m00, m10, m20 = x_axis
    m01, m11, m21 = y_axis
    m02, m12, m22 = z_axis
    trace = m00 + m11 + m22
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * scale
        qx = (m21 - m12) / scale
        qy = (m02 - m20) / scale
        qz = (m10 - m01) / scale
    elif m00 > m11 and m00 > m22:
        scale = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        qw = (m21 - m12) / scale
        qx = 0.25 * scale
        qy = (m01 + m10) / scale
        qz = (m02 + m20) / scale
    elif m11 > m22:
        scale = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        qw = (m02 - m20) / scale
        qx = (m01 + m10) / scale
        qy = 0.25 * scale
        qz = (m12 + m21) / scale
    else:
        scale = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        qw = (m10 - m01) / scale
        qx = (m02 + m20) / scale
        qy = (m12 + m21) / scale
        qz = 0.25 * scale
    return qx, qy, qz, qw


def straight_waypoints(
    start: Pose,
    distance: float,
    count: int,
    axis="x",
    reference="world",
):
    """Generate equally spaced poses along a World or TCP-local axis."""
    if not pose_is_valid(start):
        raise ValueError("Straight start pose must be finite and valid")
    if not math.isfinite(distance) or abs(distance) < 1e-9:
        raise ValueError("Straight distance must be finite and non-zero")
    if count < 2:
        raise ValueError("A straight path needs at least two points")
    axis_vectors = {
        "x": (1.0, 0.0, 0.0),
        "y": (0.0, 1.0, 0.0),
        "z": (0.0, 0.0, 1.0),
    }
    if axis not in axis_vectors:
        raise ValueError(f"Unsupported straight axis: {axis}")
    if reference not in ("world", "tool"):
        raise ValueError(f"Unsupported straight reference: {reference}")
    direction = axis_vectors[axis]
    if reference == "tool":
        direction = _quaternion_rotate(start.orientation, direction)

    points = []
    for index in range(count):
        offset = distance * index / (count - 1)
        pose = copy.deepcopy(start)
        pose.position.x += direction[0] * offset
        pose.position.y += direction[1] * offset
        pose.position.z += direction[2] * offset
        points.append(pose)
    return points


def circle_waypoints(
    center: Pose,
    radius: float,
    count: int,
    closed=True,
    face_center=False,
    normal_axis="x",
):
    """Generate a World-frame circle normal to X/Y/Z.

    ``normal_axis`` selects the circle normal: X produces a YZ circle, Y an
    XZ circle, and Z an XY circle.  When ``face_center`` is true, TCP +Z
    points toward the center while TCP +X follows the circle normal.
    """
    if not math.isfinite(radius) or radius <= 0.0:
        raise ValueError("Circle radius must be positive and finite")
    if count < 4:
        raise ValueError("A circle needs at least four points")
    plane_axes = {
        "x": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
        "y": ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        "z": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    }
    if normal_axis not in plane_axes:
        raise ValueError(f"Unsupported circle normal axis: {normal_axis}")
    radial_u, radial_v, normal = plane_axes[normal_axis]
    points = []
    for index in range(count):
        angle = 2.0 * math.pi * index / count
        pose = Pose()
        radial = tuple(
            math.cos(angle) * u + math.sin(angle) * v
            for u, v in zip(radial_u, radial_v)
        )
        pose.position.x = center.position.x + radius * radial[0]
        pose.position.y = center.position.y + radius * radial[1]
        pose.position.z = center.position.z + radius * radial[2]
        if face_center:
            z_axis = tuple(-value for value in radial)
            x_axis = normal
            y_axis = (
                z_axis[1] * x_axis[2] - z_axis[2] * x_axis[1],
                z_axis[2] * x_axis[0] - z_axis[0] * x_axis[2],
                z_axis[0] * x_axis[1] - z_axis[1] * x_axis[0],
            )
            (
                pose.orientation.x,
                pose.orientation.y,
                pose.orientation.z,
                pose.orientation.w,
            ) = _quaternion_from_axes(x_axis, y_axis, z_axis)
        else:
            pose.orientation = copy.deepcopy(center.orientation)
        points.append(pose)
    if closed:
        closing_pose = Pose()
        closing_pose.position = copy.deepcopy(points[0].position)
        closing_pose.orientation = copy.deepcopy(points[0].orientation)
        points.append(closing_pose)
    return points


def slerp_quaternion(first, second, ratio):
    """Shortest-path spherical interpolation of two XYZW quaternions."""
    ax, ay, az, aw = _normalize_vector((first.x, first.y, first.z, first.w))
    bx, by, bz, bw = _normalize_vector((second.x, second.y, second.z, second.w))
    dot = ax * bx + ay * by + az * bz + aw * bw
    if dot < 0.0:
        bx, by, bz, bw = -bx, -by, -bz, -bw
        dot = -dot
    dot = max(-1.0, min(1.0, dot))
    if dot > 0.9995:
        return _normalize_vector((
            ax + (bx - ax) * ratio,
            ay + (by - ay) * ratio,
            az + (bz - az) * ratio,
            aw + (bw - aw) * ratio,
        ))
    theta = math.acos(dot)
    sin_theta = math.sin(theta)
    first_scale = math.sin((1.0 - ratio) * theta) / sin_theta
    second_scale = math.sin(ratio * theta) / sin_theta
    return (
        first_scale * ax + second_scale * bx,
        first_scale * ay + second_scale * by,
        first_scale * az + second_scale * bz,
        first_scale * aw + second_scale * bw,
    )


def _interpolate_pose(first, second, ratio):
    pose = Pose()
    pose.position.x = (
        first.position.x
        + (second.position.x - first.position.x) * ratio
    )
    pose.position.y = (
        first.position.y
        + (second.position.y - first.position.y) * ratio
    )
    pose.position.z = (
        first.position.z
        + (second.position.z - first.position.z) * ratio
    )
    interpolated = slerp_quaternion(
        first.orientation, second.orientation, ratio
    )
    (
        pose.orientation.x,
        pose.orientation.y,
        pose.orientation.z,
        pose.orientation.w,
    ) = interpolated
    return pose


def linear_pose_waypoints(start, end, count):
    """Interpolate a straight Cartesian 6D-pose path between two TCP poses."""
    if not pose_is_valid(start) or not pose_is_valid(end):
        raise ValueError("Linear TCP endpoints must be finite and valid")
    if count < 2:
        raise ValueError("A linear TCP path needs at least two points")
    distance = math.sqrt(
        (end.position.x - start.position.x) ** 2
        + (end.position.y - start.position.y) ** 2
        + (end.position.z - start.position.z) ** 2
    )
    if distance < 1e-9:
        raise ValueError("Linear TCP endpoints must have different positions")
    return [
        _interpolate_pose(start, end, index / (count - 1))
        for index in range(count)
    ]


# A World axis this close to the seam is the seam's nominal direction, not a
# weave direction: projecting it onto the seam normal leaves a tiny, unstable
# residual (World Y vs a seam taught along World Y).  The taught START/GOAL
# then re-align the World plane instead: the weave stays horizontal and
# perpendicular to the actual seam.
NOMINAL_SEAM_AXIS_COS = math.cos(math.radians(45.0))


def _world_axis_weave_direction(axis, tangent, orientation):
    """Weave direction for a World X/Y axis that runs along the seam, else None."""
    if abs(sum(a * b for a, b in zip(axis, tangent))) < NOMINAL_SEAM_AXIS_COS or axis[2] != 0.0:
        return None
    horizontal = (-tangent[1], tangent[0], 0.0)  # World Z x seam
    try:
        horizontal = _normalize_vector(horizontal)
    except ValueError:
        return None  # vertical seam: no horizontal weave plane
    lateral = _quaternion_rotate(orientation, (0.0, 1.0, 0.0))  # torch tool Y keeps +A's side
    if sum(a * b for a, b in zip(horizontal, lateral)) < 0.0:
        horizontal = tuple(-value for value in horizontal)
    return horizontal


def torch_cross_seam_weave_direction(seam_start, seam_goal):
    """Weave direction perpendicular to the seam and to the torch axis (at seam_start), +A on the tool +Y side.

    A vertical (3G) seam has no horizontal weave plane, and a World axis can be the plate normal (in/out weave);
    the torch-perpendicular plane spans the joint symmetrically for a fillet and a groove alike.
    """
    tangent = _normalize_vector(tuple(
        getattr(seam_goal.position, a) - getattr(seam_start.position, a) for a in ("x", "y", "z")))
    torch = _quaternion_rotate(seam_start.orientation, (0.0, 0.0, 1.0))
    direction = _normalize_vector((
        torch[1] * tangent[2] - torch[2] * tangent[1],
        torch[2] * tangent[0] - torch[0] * tangent[2],
        torch[0] * tangent[1] - torch[1] * tangent[0],
    ))  # raises ValueError when the torch runs along the seam
    lateral = _quaternion_rotate(seam_start.orientation, (0.0, 1.0, 0.0))
    if sum(a * b for a, b in zip(direction, lateral)) < 0.0:
        direction = tuple(-value for value in direction)
    return direction


def weaving_from_path(
    source_points,
    amplitude,
    cycles,
    samples_per_cycle,
    transverse_axis="tool_y",
    transverse_vector=None,
    pattern="sine",
    start_side="left",
):
    """Resample a seam and add sine or forward-bulged crescent weave.

    ``start_side`` picks the first excursion: "left" goes to +A first (the
    left-dwell peak, the original behaviour), "right" goes to -A first.

    ``transverse_vector`` is a World-frame direction supplied by a sensed
    geometry pipeline.  When present it takes priority over the generic
    tool/world-axis selector, while manual paths retain the old behavior.
    """
    if len(source_points) < 2:
        raise ValueError("Teach at least two source points before weaving")
    if not math.isfinite(amplitude) or amplitude <= 0.0:
        raise ValueError("Weave amplitude must be positive and finite")
    if cycles < 1 or samples_per_cycle < 4:
        raise ValueError("Weave requires cycles >= 1 and samples/cycle >= 4")
    if pattern not in ("sine", "crescent"):
        raise ValueError("Weave pattern must be sine or crescent")
    start_sign = weave_start_sign(start_side)
    axis_vectors = {
        "tool_x": (1.0, 0.0, 0.0),
        "tool_y": (0.0, 1.0, 0.0),
        "tool_z": (0.0, 0.0, 1.0),
        "world_x": (1.0, 0.0, 0.0),
        "world_y": (0.0, 1.0, 0.0),
        "world_z": (0.0, 0.0, 1.0),
    }
    if transverse_axis not in axis_vectors:
        raise ValueError(f"Unsupported weave axis: {transverse_axis}")

    segment_lengths = []
    for first, second in zip(source_points[:-1], source_points[1:]):
        length = math.sqrt(
            (second.position.x - first.position.x) ** 2
            + (second.position.y - first.position.y) ** 2
            + (second.position.z - first.position.z) ** 2
        )
        segment_lengths.append(length)
    total_length = sum(segment_lengths)
    if total_length < 1e-9:
        raise ValueError("Taught seam has zero length")

    pitch_m = total_length / cycles
    # Two forward-facing half-moons per cycle. The bound keeps seam progress
    # strictly increasing: ds/dphase = pitch/(2*pi) + bulge*sin(2*phase).
    crescent_bulge_m = min(0.5 * amplitude, pitch_m / (4.0 * math.pi))

    sample_count = cycles * samples_per_cycle
    points = []
    segment_index = 0
    distance_before_segment = 0.0
    for sample_index in range(sample_count + 1):
        ratio = sample_index / sample_count
        phase = 2.0 * math.pi * cycles * ratio
        target_distance = total_length * ratio
        if pattern == "crescent":
            target_distance += 0.5 * crescent_bulge_m * (1.0 - math.cos(2.0 * phase))
        while (
            segment_index < len(segment_lengths) - 1
            and target_distance
            > distance_before_segment + segment_lengths[segment_index]
        ):
            distance_before_segment += segment_lengths[segment_index]
            segment_index += 1
        segment_length = segment_lengths[segment_index]
        if segment_length < 1e-12:
            local_ratio = 0.0
        else:
            local_ratio = (
                target_distance - distance_before_segment
            ) / segment_length
        first = source_points[segment_index]
        second = source_points[segment_index + 1]
        pose = _interpolate_pose(first, second, local_ratio)
        tangent = _normalize_vector(
            (
                second.position.x - first.position.x,
                second.position.y - first.position.y,
                second.position.z - first.position.z,
            )
        )
        preferred = transverse_vector
        if preferred is None:
            preferred = axis_vectors[transverse_axis]
            if transverse_axis.startswith("tool_"):
                preferred = _quaternion_rotate(pose.orientation, preferred)
            else:
                preferred = _world_axis_weave_direction(
                    preferred, tangent, pose.orientation) or preferred
        dot = sum(a * b for a, b in zip(preferred, tangent))
        transverse = tuple(
            preferred[index] - dot * tangent[index] for index in range(3)
        )
        try:
            transverse = _normalize_vector(transverse)
        except ValueError:
            fallback = min(
                axis_vectors.values(),
                key=lambda axis: abs(
                    sum(a * b for a, b in zip(axis, tangent))
                ),
            )
            fallback_dot = sum(
                a * b for a, b in zip(fallback, tangent)
            )
            transverse = _normalize_vector(
                tuple(
                    fallback[index] - fallback_dot * tangent[index]
                    for index in range(3)
                )
            )
        offset = start_sign * amplitude * math.sin(phase)
        pose.position.x += transverse[0] * offset
        pose.position.y += transverse[1] * offset
        pose.position.z += transverse[2] * offset
        points.append(pose)
    return points


# operator 2026-11-24: the H-beam 3G cap (288 mm seam, pitch 2.5 mm) needs 115 cycles; was 100
MAX_WEAVE_CYCLES = 400


def weave_cycles_for_pitch(length_m, pitch_mm, max_cycles=MAX_WEAVE_CYCLES):
    """Use whole cycles so the weave starts and ends on its centerline.

    The requested pitch is a maximum. The actual pitch is length / cycles.
    """
    if not math.isfinite(length_m) or length_m <= 0.0:
        raise ValueError("Weave seam length must be positive and finite")
    if not math.isfinite(pitch_mm) or not 0.1 <= pitch_mm <= 100.0:
        raise ValueError("Weave pitch must be in 0.1..100 mm/cycle")
    cycles = max(1, math.ceil(length_m * 1000.0 / pitch_mm - 1e-9))
    if cycles > max_cycles:
        raise ValueError(f"Weave requires {cycles} cycles; increase pitch (max {max_cycles})")
    return cycles


WEAVE_START_SIDES = ("left", "right")


def weave_start_sign(start_side):
    """+1 when the weave first goes to the left-dwell (+A) peak, -1 for the right-dwell (-A) peak."""
    if start_side not in WEAVE_START_SIDES:
        raise ValueError("Weave first side must be left or right")
    return 1.0 if start_side == "left" else -1.0


def sine_weaving_with_dwell(
    source_points, amplitude, cycles, left_dwell_s=0.0, right_dwell_s=0.0,
    transverse_axis="tool_y", transverse_vector=None, pattern="sine",
    start_side="left",
):
    """Generate a smooth ±amplitude sine/crescent with peak holds.

    The left dwell always holds at the +A peak and the right dwell at -A;
    ``start_side`` only changes which of them the weave reaches first.
    """
    if not all(math.isfinite(v) and 0.0 <= v <= 10.0 for v in
               (left_dwell_s, right_dwell_s)):
        raise ValueError("Weave dwell must be in 0..10 seconds")
    # Twelve samples put exact points at the ±A peaks, while retaining
    # intermediate samples to round the turns rather than form a zigzag.
    samples_per_cycle = 12
    points = weaving_from_path(
        source_points, amplitude, cycles, samples_per_cycle,
        transverse_axis, transverse_vector, pattern, start_side,
    )
    points[0] = copy.deepcopy(source_points[0])
    points[-1] = copy.deepcopy(source_points[-1])
    first_dwell_s, second_dwell_s = (
        (left_dwell_s, right_dwell_s) if start_side == "left" else (right_dwell_s, left_dwell_s))
    holds = [0.0] * len(points)
    for cycle in range(cycles):
        holds[cycle * samples_per_cycle + 3] = first_dwell_s
        holds[cycle * samples_per_cycle + 9] = second_dwell_s
    return points, holds


def circular_weaving_from_path(
    source_points,
    radius,
    cycles,
    samples_per_cycle,
    radial_axis="tool_y",
    radial_vector=None,
    plane="cross_section",
):
    """Resample a seam and orbit its centerline with a circular TCP weave.

    plane "cross_section": the circle lies perpendicular to the seam (radial axis + tangent x radial).
    plane "travel": the circle lies in the radial axis + seam tangent plane, so it never moves along the
    third axis (the torch / joint direction for a torch-perpendicular radial axis) - 3G.

    The selected radial axis is projected perpendicular to the local path
    tangent; the second radial axis is derived orthogonally.  A one-cycle
    smooth ramp at each end brings the path onto/off the circle at the seam
    centerline, avoiding a discontinuous jump from a straight lead-in/out.
    TCP orientation follows the unmodified source path.
    """
    if len(source_points) < 2:
        raise ValueError("Teach at least two source points before weaving")
    if not math.isfinite(radius) or radius <= 0.0:
        raise ValueError("Circle weave radius must be positive and finite")
    if cycles < 1 or samples_per_cycle < 8:
        raise ValueError(
            "Circle weave requires cycles >= 1 and samples/cycle >= 8"
        )
    axis_vectors = {
        "tool_x": (1.0, 0.0, 0.0),
        "tool_y": (0.0, 1.0, 0.0),
        "tool_z": (0.0, 0.0, 1.0),
        "world_x": (1.0, 0.0, 0.0),
        "world_y": (0.0, 1.0, 0.0),
        "world_z": (0.0, 0.0, 1.0),
    }
    if radial_axis not in axis_vectors:
        raise ValueError(f"Unsupported circle-weave radial axis: {radial_axis}")
    if plane not in ("cross_section", "travel"):
        raise ValueError(f"Unsupported circle-weave plane: {plane}")

    segment_lengths = []
    for first, second in zip(source_points[:-1], source_points[1:]):
        segment_lengths.append(math.sqrt(
            (second.position.x - first.position.x) ** 2
            + (second.position.y - first.position.y) ** 2
            + (second.position.z - first.position.z) ** 2
        ))
    total_length = sum(segment_lengths)
    if total_length < 1e-9:
        raise ValueError("Taught seam has zero length")

    sample_count = cycles * samples_per_cycle
    points = []
    segment_index = 0
    distance_before_segment = 0.0
    for sample_index in range(sample_count + 1):
        ratio = sample_index / sample_count
        target_distance = total_length * ratio
        while (
            segment_index < len(segment_lengths) - 1
            and target_distance
            > distance_before_segment + segment_lengths[segment_index]
        ):
            distance_before_segment += segment_lengths[segment_index]
            segment_index += 1
        segment_length = segment_lengths[segment_index]
        local_ratio = (
            0.0 if segment_length < 1e-12
            else (target_distance - distance_before_segment) / segment_length
        )
        first = source_points[segment_index]
        second = source_points[segment_index + 1]
        pose = _interpolate_pose(first, second, local_ratio)
        tangent = _normalize_vector((
            second.position.x - first.position.x,
            second.position.y - first.position.y,
            second.position.z - first.position.z,
        ))
        preferred = radial_vector
        if preferred is None:
            preferred = axis_vectors[radial_axis]
            if radial_axis.startswith("tool_"):
                preferred = _quaternion_rotate(pose.orientation, preferred)
            else:
                preferred = _world_axis_weave_direction(
                    preferred, tangent, pose.orientation) or preferred
        projection = sum(a * b for a, b in zip(preferred, tangent))
        primary = tuple(
            preferred[index] - projection * tangent[index]
            for index in range(3)
        )
        try:
            primary = _normalize_vector(primary)
        except ValueError:
            fallback = min(
                axis_vectors.values(),
                key=lambda axis: abs(sum(a * b for a, b in zip(axis, tangent))),
            )
            fallback_projection = sum(
                a * b for a, b in zip(fallback, tangent)
            )
            primary = _normalize_vector(tuple(
                fallback[index] - fallback_projection * tangent[index]
                for index in range(3)
            ))
        secondary = tangent if plane == "travel" else _normalize_vector((
            tangent[1] * primary[2] - tangent[2] * primary[1],
            tangent[2] * primary[0] - tangent[0] * primary[2],
            tangent[0] * primary[1] - tangent[1] * primary[0],
        ))
        phase_cycles = cycles * ratio
        ramp = min(1.0, phase_cycles, cycles - phase_cycles)
        envelope = math.sin(0.5 * math.pi * max(0.0, ramp)) ** 2
        phase = 2.0 * math.pi * phase_cycles
        primary_offset = radius * envelope * math.cos(phase)
        secondary_offset = radius * envelope * math.sin(phase)
        for axis, first_component, second_component in zip(
            ("x", "y", "z"), primary, secondary
        ):
            setattr(
                pose.position,
                axis,
                getattr(pose.position, axis)
                + primary_offset * first_component
                + secondary_offset * second_component,
            )
        points.append(pose)
    return points


def weaving_waypoints(
    start: Pose,
    length: float,
    amplitude: float,
    cycles: int,
    samples_per_cycle: int,
):
    """Generate a World-Y seam with sinusoidal World-Z weaving."""
    values = (length, amplitude)
    if not all(math.isfinite(value) and value > 0.0 for value in values):
        raise ValueError("Weave length and amplitude must be positive")
    if cycles < 1 or samples_per_cycle < 4:
        raise ValueError("Weave requires cycles >= 1 and samples/cycle >= 4")
    sample_count = cycles * samples_per_cycle
    points = []
    for index in range(sample_count + 1):
        ratio = index / sample_count
        pose = Pose()
        pose.position.x = start.position.x
        pose.position.y = start.position.y + length * ratio
        pose.position.z = (
            start.position.z
            + amplitude * math.sin(2.0 * math.pi * cycles * ratio)
        )
        pose.orientation = start.orientation
        points.append(pose)
    return points


def scale_trajectory_speed(trajectory, velocity_scale: float):
    """Scale RobotTrajectory timing, velocity, and acceleration in place."""
    if (
        not math.isfinite(velocity_scale)
        or velocity_scale <= 0.0
        or velocity_scale > 1.0
    ):
        raise ValueError("Velocity scale must be in the range (0.0, 1.0]")
    joint_trajectory = trajectory.joint_trajectory
    for point in joint_trajectory.points:
        duration = (
            float(point.time_from_start.sec)
            + float(point.time_from_start.nanosec) * 1e-9
        )
        scaled_duration = duration / velocity_scale
        point.time_from_start.sec = int(scaled_duration)
        point.time_from_start.nanosec = int(
            round((scaled_duration - int(scaled_duration)) * 1e9)
        )
        if point.time_from_start.nanosec >= 1_000_000_000:
            point.time_from_start.sec += 1
            point.time_from_start.nanosec -= 1_000_000_000
        point.velocities = [
            value * velocity_scale for value in point.velocities
        ]
        point.accelerations = [
            value * velocity_scale * velocity_scale
            for value in point.accelerations
        ]
    return trajectory


def tcp_progress(trajectory, fk_position, joint_names):
    """Cumulative TCP distance in metres, with joints resolved by name.

    Stationary samples and pure rotations cannot define a translational speed
    profile and are rejected instead of adding fictitious TCP travel.
    """
    points = trajectory.joint_trajectory.points
    names = list(trajectory.joint_trajectory.joint_names)
    if (len(set(names)) != len(names) or len(joint_names) != len(names)
            or set(names) != set(joint_names)):
        raise ValueError("TCP progress requires exactly the arm's unique joint names")
    order = [names.index(name) for name in joint_names]
    previous_xyz = None
    progress = []
    for point in points:
        if len(point.positions) != len(names):
            raise ValueError("TCP progress needs one position per joint")
        q = [point.positions[i] for i in order]
        xyz = fk_position(q)
        if len(xyz) != 3 or not all(math.isfinite(value) for value in (*q, *xyz)):
            raise ValueError("TCP progress requires finite joint positions and FK coordinates")
        if previous_xyz is None:
            progress.append(0.0)
        else:
            step = math.dist(xyz, previous_xyz)
            if step <= 1e-12:
                raise ValueError("Constant TCP speed requires translation between every sample; stationary or rotation-only segment")
            progress.append(progress[-1] + step)
        previous_xyz = xyz
    return progress


def max_joint_speeds(trajectory):
    """Largest |dq/dt| per joint over the trajectory's own timing (rad/s)."""
    points = trajectory.joint_trajectory.points
    count = len(points[0].positions) if points else 0
    peak = [0.0] * count
    for a, b in zip(points, points[1:]):
        dt = (b.time_from_start.sec + b.time_from_start.nanosec * 1e-9
              - a.time_from_start.sec - a.time_from_start.nanosec * 1e-9)
        if dt > 1e-9:
            for j in range(count):
                peak[j] = max(peak[j], abs(b.positions[j] - a.positions[j]) / dt)
    return peak


def retime_trajectory_constant_velocity(
    trajectory, ramp_fraction=0.2, ramp_duration_s=None, progress=None,
    target_speed=None, smooth_ramp=False,
):
    """Reshape a RobotTrajectory's timing into a constant-velocity trapezoid.

    Positions and point order are untouched; only timing (and the
    velocities/accelerations derived from it) change, in place. This trades
    MoveIt's jerk-limited S-curve (smooth but always accelerating/
    decelerating) for a cruise at constant speed bounded by linear ramps.
    Positions and waypoints remain unchanged.

    By default, ``ramp_fraction`` is the fraction of the total duration spent
    accelerating and, symmetrically, decelerating (each end), while preserving
    the input duration.

    When ``ramp_duration_s`` is provided, the input average path speed becomes
    the constant cruise speed.  A fixed ramp of that duration is added at each
    end; together the two half-speed ramps add one ramp duration to the total
    trajectory time.  This mode is intended for a physical TCP-speed target:
    the target is the steady welding speed, not the whole-path average.

    ``progress`` (cumulative distance per point, e.g. tcp_progress()) sets what "constant" means: TCP path length
    gives a constant TCP speed. Default: joint-space distance (constant joint speed; the TCP speed then drifts
    with the arm posture - 20261019: 8.3 -> 11.2 mm/s along a 10 mm/s weld).

    ``target_speed`` sets the cruise distance/second explicitly and requires
    a fixed ramp and a supplied progress metric.

    ``smooth_ramp`` (needs ``progress``) shapes each ramp's speed as
    smoothstep 3u^2 - 2u^3 instead of a straight line, so acceleration starts
    and ends at zero and jerk stays bounded.  The ramp covers the same
    distance (half the cruise speed times the ramp time) in the same time, so
    lead-in/out lengths and total duration are unchanged.  Joint velocities
    and accelerations then come from the exact path speed profile times the
    path's joint derivatives dq/ds (q' = dq/ds s', q'' = d2q/ds2 s'^2 + dq/ds
    s'') instead of finite differences in time, which would turn sample
    spacing into spurious jerk.
    """
    if not 0.0 < ramp_fraction <= 0.5:
        raise ValueError("ramp_fraction must be in (0.0, 0.5]")
    points = trajectory.joint_trajectory.points
    if len(points) < 2:
        return trajectory

    total_time = trajectory_duration_seconds(trajectory)
    if total_time <= 1e-9:
        return trajectory

    if progress is not None:
        distances = [float(d) for d in progress]
        if (len(distances) != len(points) or not all(math.isfinite(value) for value in distances)
                or distances[0] != 0.0
                or any(second <= first for first, second in zip(distances, distances[1:]))):
            raise ValueError("progress must start at zero and give one finite strictly increasing distance per point")
    else:
        # Cumulative joint-space Euclidean distance as a path-progress metric.
        # This needs no forward kinematics and stays monotonic along the path.
        distances = [0.0]
        for previous, current in zip(points, points[1:]):
            step = math.sqrt(sum(
                (b - a) ** 2
                for a, b in zip(previous.positions, current.positions)
            ))
            distances.append(distances[-1] + step)
    total_distance = distances[-1]
    if total_distance <= 1e-9:
        return trajectory

    if target_speed is not None:
        if (progress is None or ramp_duration_s is None or not math.isfinite(target_speed)
                or target_speed <= 0.0):
            raise ValueError("target_speed needs positive finite speed, TCP progress and a fixed ramp")

    if ramp_duration_s is None:
        ramp_time = ramp_fraction * total_time
        cruise_speed = total_distance / (total_time - ramp_time)
    else:
        requested_ramp_time = float(ramp_duration_s)
        if not math.isfinite(requested_ramp_time) or requested_ramp_time <= 0.0:
            raise ValueError("ramp_duration_s must be finite and greater than zero")
        nominal_duration = total_time if target_speed is None else total_distance / target_speed
        ramp_time = min(requested_ramp_time, nominal_duration)
        cruise_speed = total_distance / nominal_duration
        total_time = nominal_duration + ramp_time
    ramp_distance = 0.5 * cruise_speed * ramp_time

    if smooth_ramp and progress is None:
        raise ValueError("smooth_ramp needs a progress metric")

    def ramp_time_for(distance):
        """Time into a ramp from rest that covers ``distance``."""
        if not smooth_ramp:
            return math.sqrt(2.0 * ramp_time * distance / cruise_speed)
        # smoothstep speed: distance(u) = V T (u^3 - u^4 / 2), increasing on [0, 1]
        target = min(0.5, max(0.0, distance / (cruise_speed * ramp_time)))
        low, high = 0.0, 1.0
        for _ in range(60):
            middle = 0.5 * (low + high)
            if middle ** 3 - 0.5 * middle ** 4 < target:
                low = middle
            else:
                high = middle
        return 0.5 * (low + high) * ramp_time

    def time_for_distance(distance):
        if distance <= ramp_distance:
            return ramp_time_for(distance)
        if distance >= total_distance - ramp_distance:
            return total_time - ramp_time_for(total_distance - distance)
        return ramp_time + (distance - ramp_distance) / cruise_speed

    def path_speed(t):
        """Exact (s', s'') of the smoothstep profile at time t."""
        if t < ramp_time:
            u, sign = t / ramp_time, 1.0
        elif t > total_time - ramp_time:
            u, sign = (total_time - t) / ramp_time, -1.0
        else:
            return cruise_speed, 0.0
        u = min(1.0, max(0.0, u))
        return (cruise_speed * (3.0 * u * u - 2.0 * u ** 3),
                sign * cruise_speed / ramp_time * (6.0 * u - 6.0 * u * u))

    new_times = [time_for_distance(distance) for distance in distances]
    for index in range(1, len(new_times)):
        if new_times[index] < new_times[index - 1]:
            new_times[index] = new_times[index - 1]

    for point, t in zip(points, new_times):
        point.time_from_start.sec = int(t)
        point.time_from_start.nanosec = int(round((t - int(t)) * 1e9))
        if point.time_from_start.nanosec >= 1_000_000_000:
            point.time_from_start.sec += 1
            point.time_from_start.nanosec -= 1_000_000_000

    joint_count = len(points[0].positions)
    last = len(points) - 1

    def finite_difference(values, index):
        if index == 0 or index == last:
            return [0.0] * joint_count
        dt = new_times[index + 1] - new_times[index - 1]
        if dt <= 1e-9:
            return [0.0] * joint_count
        return [
            (values[index + 1][joint] - values[index - 1][joint]) / dt
            for joint in range(joint_count)
        ]

    positions = [list(point.positions) for point in points]
    if smooth_ramp:
        # dq/ds and d2q/ds2 from the path geometry (3-point formulas on the
        # possibly uneven progress grid), timed by the exact s'(t), s''(t).
        def path_derivatives(index):
            if index == 0:
                a, b = 0, 1
                first = [(positions[b][j] - positions[a][j]) / (distances[b] - distances[a])
                         for j in range(joint_count)]
                return first, [0.0] * joint_count
            if index == last:
                a, b = last - 1, last
                first = [(positions[b][j] - positions[a][j]) / (distances[b] - distances[a])
                         for j in range(joint_count)]
                return first, [0.0] * joint_count
            h1 = distances[index] - distances[index - 1]
            h2 = distances[index + 1] - distances[index]
            first, second = [], []
            for j in range(joint_count):
                back = (positions[index][j] - positions[index - 1][j]) / h1
                forward = (positions[index + 1][j] - positions[index][j]) / h2
                first.append((h2 * back + h1 * forward) / (h1 + h2))
                second.append(2.0 * (forward - back) / (h1 + h2))
            return first, second

        velocities, accelerations = [], []
        for index, t in enumerate(new_times):
            speed, rate = path_speed(t)
            first, second = path_derivatives(index)
            velocities.append([d * speed for d in first])
            accelerations.append([dd * speed * speed + d * rate for d, dd in zip(first, second)])
        velocities[0] = velocities[-1] = [0.0] * joint_count
        accelerations[0] = accelerations[-1] = [0.0] * joint_count
    else:
        velocities = [
            finite_difference(positions, index) for index in range(len(points))
        ]
        accelerations = [
            finite_difference(velocities, index) for index in range(len(points))
        ]
    for point, velocity, acceleration in zip(points, velocities, accelerations):
        point.velocities = velocity
        point.accelerations = acceleration
    return trajectory


def trajectory_duration_seconds(trajectory):
    """Return the final JointTrajectory timestamp in seconds."""
    points = trajectory.joint_trajectory.points
    if not points:
        return 0.0
    stamp = points[-1].time_from_start
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def cartesian_path_length(waypoints):
    """Return translational polyline length in metres."""
    return sum(
        math.sqrt(
            (second.position.x - first.position.x) ** 2
            + (second.position.y - first.position.y) ** 2
            + (second.position.z - first.position.z) ** 2
        )
        for first, second in zip(waypoints, waypoints[1:])
    )


def scale_trajectory_to_tcp_speed(trajectory, waypoints, tcp_speed_m_s):
    """Scale timing to a requested average TCP speed without speeding past limits.

    Returns ``(applied_scale, achieved_speed_m_s)``. A target faster than the
    MoveIt-produced trajectory is capped at the original safe trajectory.
    """
    target = float(tcp_speed_m_s)
    if not math.isfinite(target) or target <= 0.0:
        raise ValueError("TCP speed must be greater than zero")
    length = cartesian_path_length(waypoints)
    duration = trajectory_duration_seconds(trajectory)
    if length <= 1e-9:
        raise ValueError("TCP speed mode needs a translational path")
    if duration <= 1e-9:
        raise ValueError("MoveIt trajectory has no usable timing")
    desired_duration = length / target
    applied_scale = min(1.0, duration / desired_duration)
    scale_trajectory_speed(trajectory, applied_scale)
    achieved_duration = duration / applied_scale
    return applied_scale, length / achieved_duration


def midpoint_pose(first, second):
    """Return the 1:1 internal division point, keeping the first TCP attitude."""
    if not pose_is_valid(first) or not pose_is_valid(second):
        raise ValueError("both touch poses must be valid")
    result = copy.deepcopy(first)
    result.position.x = (first.position.x + second.position.x) * 0.5
    result.position.y = (first.position.y + second.position.y) * 0.5
    result.position.z = (first.position.z + second.position.z) * 0.5
    return result


def quaternion_angular_distance(first, second):
    first_q = (first.x, first.y, first.z, first.w)
    second_q = (second.x, second.y, second.z, second.w)
    first_norm = math.sqrt(sum(value * value for value in first_q))
    second_norm = math.sqrt(sum(value * value for value in second_q))
    if first_norm < 1e-12 or second_norm < 1e-12:
        return math.inf
    dot = abs(sum(
        a * b / (first_norm * second_norm)
        for a, b in zip(first_q, second_q)
    ))
    return 2.0 * math.acos(max(-1.0, min(1.0, dot)))


def named_tcp_linear_waypoints(start, goal):
    """Sample a named TCP transition with linear XYZ and orientation SLERP."""
    distance = math.sqrt(sum(
        (getattr(goal.position, axis) - getattr(start.position, axis)) ** 2
        for axis in ("x", "y", "z")
    ))
    angle = quaternion_angular_distance(start.orientation, goal.orientation)
    count = max(
        2,
        math.ceil(distance / 0.005) + 1,
        math.ceil(angle / math.radians(2.0)) + 1,
    )
    if distance < 1e-9:
        # Re-orientation in place is a valid named-pose transition; only weld
        # lines (linear_pose_waypoints) require distinct endpoints.
        if not pose_is_valid(start) or not pose_is_valid(goal):
            raise ValueError("Named TCP endpoints must be finite and valid")
        return [
            _interpolate_pose(start, goal, index / (count - 1))
            for index in range(count)
        ]
    return linear_pose_waypoints(start, goal, count)


def pose_with_rpy_offset(pose, roll, pitch, yaw, reference="tool"):
    """Apply an RPY orientation offset about either tool or World axes."""
    result = copy.deepcopy(pose)
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    offset = (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )
    original = (
        pose.orientation.x,
        pose.orientation.y,
        pose.orientation.z,
        pose.orientation.w,
    )
    reference = str(reference).strip().lower()
    if reference == "tool":
        first, second = original, offset
    elif reference == "world":
        first, second = offset, original
    else:
        raise ValueError("RPY reference must be 'tool' or 'world'")
    ax, ay, az, aw = first
    bx, by, bz, bw = second
    composed = (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )
    norm = math.sqrt(sum(value * value for value in composed))
    if norm < 1e-12:
        raise ValueError("RPY adjustment produced an invalid orientation")
    (
        result.orientation.x,
        result.orientation.y,
        result.orientation.z,
        result.orientation.w,
    ) = (value / norm for value in composed)
    return result


def _quaternion_rotate_vector(orientation, vector):
    """Rotate a 3-vector by a geometry_msgs quaternion."""
    q = (
        float(orientation.x),
        float(orientation.y),
        float(orientation.z),
        float(orientation.w),
    )
    norm = math.sqrt(sum(value * value for value in q))
    if norm < 1e-12:
        raise ValueError("orientation quaternion has near-zero length")
    qx, qy, qz, qw = (value / norm for value in q)
    vx, vy, vz = (float(value) for value in vector)
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + qw * tx + qy * tz - qz * ty,
        vy + qw * ty + qz * tx - qx * tz,
        vz + qw * tz + qx * ty - qy * tx,
    )


def transform_xyz(transform, xyz):
    """Transform one finite XYZ point using geometry_msgs/TransformStamped."""
    values = tuple(float(value) for value in xyz)
    if len(values) != 3 or not all(math.isfinite(value) for value in values):
        raise ValueError("Wide Sensing point must contain three finite values")
    rotated = _quaternion_rotate_vector(
        transform.transform.rotation,
        values,
    )
    translation = transform.transform.translation
    return (
        rotated[0] + float(translation.x),
        rotated[1] + float(translation.y),
        rotated[2] + float(translation.z),
    )


def tcp_position_is_valid(target_pose):
    return target_pose is not None and all(
        math.isfinite(float(getattr(target_pose.position, axis)))
        for axis in ("x", "y", "z")
    )


def position_only_goal_constraints(planning_group, target_pose, tolerance=0.001):
    """Build a World-frame TCP position goal without orientation constraints."""
    if not tcp_position_is_valid(target_pose):
        raise ValueError("position-only target XYZ is invalid")
    if tolerance <= 0.0:
        raise ValueError("position-only tolerance must be positive")
    primitive = SolidPrimitive()
    primitive.type = SolidPrimitive.SPHERE
    primitive.dimensions = [float(tolerance)]
    center = Pose()
    center.position = copy.deepcopy(target_pose.position)
    center.orientation.w = 1.0
    position = PositionConstraint()
    position.header.frame_id = "World"
    position.link_name = tip_link_for_group(planning_group)
    position.constraint_region.primitives = [primitive]
    position.constraint_region.primitive_poses = [center]
    position.weight = 1.0
    constraints = Constraints()
    constraints.position_constraints.append(position)
    return constraints


def tcp_pose_goal_constraints(
    planning_group,
    target_pose,
    position_tolerance=0.001,
    orientation_tolerance=0.01,
):
    """Use corrected XYZ together with the orientation captured for this pose."""
    if not pose_is_valid(target_pose):
        raise ValueError("complete TCP target pose is invalid")
    constraints = position_only_goal_constraints(
        planning_group, target_pose, position_tolerance
    )
    orientation = OrientationConstraint()
    orientation.header.frame_id = "World"
    orientation.link_name = tip_link_for_group(planning_group)
    orientation.orientation = copy.deepcopy(target_pose.orientation)
    orientation.absolute_x_axis_tolerance = float(orientation_tolerance)
    orientation.absolute_y_axis_tolerance = float(orientation_tolerance)
    orientation.absolute_z_axis_tolerance = float(orientation_tolerance)
    orientation.weight = 1.0
    constraints.orientation_constraints.append(orientation)
    return constraints


def pose_with_local_rpy_offset(pose, roll, pitch, yaw):
    """Backward-compatible helper for a tool-frame RPY adjustment."""
    return pose_with_rpy_offset(pose, roll, pitch, yaw, "tool")


WELD_WEAVE_SAMPLES_PER_CYCLE = 12


def weld_weave_geometry(
    seam_start, seam_goal, pattern, amplitude_mm, pitch_mm, axis,
    left_dwell_s=0.0, right_dwell_s=0.0, transverse_vector=None, circle_plane="cross_section",
    start_side="left",
):
    """Derive whole cycles from pitch and build one consistent weld weave."""
    weave_start_sign(start_side)
    seam_length = math.sqrt(sum(
        (getattr(seam_goal.position, component)
         - getattr(seam_start.position, component)) ** 2
        for component in ("x", "y", "z")
    ))
    cycles = weave_cycles_for_pitch(seam_length, float(pitch_mm))
    amplitude = float(amplitude_mm) * 0.001
    if not math.isfinite(amplitude) or not 0.0001 <= amplitude <= 0.05:
        raise ValueError("Weave one-side amplitude must be in 0.1..50 mm")
    if pattern in ("sine", "crescent"):
        points, holds = sine_weaving_with_dwell(
            (seam_start, seam_goal), amplitude, cycles,
            float(left_dwell_s), float(right_dwell_s), axis,
            transverse_vector, pattern, start_side,
        )
    elif pattern == "circle":
        if float(left_dwell_s) != 0.0 or float(right_dwell_s) != 0.0:
            raise ValueError("Circle weave has no left/right peaks; set dwell to 0 or use sine")
        if start_side != "left":
            raise ValueError("Circle weave has no left/right first side; set it to left or use sine")
        points = circular_weaving_from_path(
            (seam_start, seam_goal), amplitude, cycles,
            WELD_WEAVE_SAMPLES_PER_CYCLE, axis, transverse_vector, circle_plane or "cross_section",
        )
        holds = [0.0] * len(points)
    else:
        raise ValueError("Weld weave pattern must be sine, crescent or circle")
    return points, holds, cycles, seam_length * 1000.0 / cycles


def weave_path_speed_m_s(seam_length_m, path_length_m, travel_mm_s, holds):
    """Nominal TCP speed for requested average seam advance, including dwell."""
    target_s = seam_length_m / (travel_mm_s * 0.001)
    moving_s = target_s - sum(holds)
    if moving_s <= 0.0:
        raise ValueError(
            "Weave dwell exceeds travel-time target; lower dwell or seam speed"
        )
    if path_length_m <= 0.0 or seam_length_m <= 0.0:
        raise ValueError("Weave path has no usable travel distance")
    return path_length_m / moving_s


def validated_seam_speed_factor(value):
    """Accept harmless round-off above one, but reject invalid geometry."""
    factor = float(value)
    if not math.isfinite(factor) or factor <= 0.0 or factor > 1.0 + 1e-9:
        raise ValueError("invalid path/seam speed factor")
    return min(factor, 1.0)


def resample_uniform_progress(trajectory, progress, spacing):
    """Resample a trajectory to points evenly spaced in ``progress``, in place.

    MoveIt's Cartesian samples can be very uneven (a 0.2 mm step between
    13 mm steps); a constant-speed retiming then gives that tiny step a tiny
    time, and the finite-difference derivatives spike far beyond the real
    motion.  New points interpolate joint positions linearly between the
    original neighbours (the original start and end are kept exactly).
    Returns the progress of the new points.
    """
    points = trajectory.joint_trajectory.points
    if not math.isfinite(spacing) or spacing <= 0.0:
        raise ValueError("TCP sample spacing must be finite and positive")
    if (len(points) < 2 or len(progress) != len(points)
            or not all(math.isfinite(s) for s in progress) or progress[0] != 0.0
            or any(b <= a for a, b in zip(progress, progress[1:]))):
        raise ValueError("TCP sample progress must start at zero and be strictly increasing")
    total = progress[-1]
    count = max(2, int(math.ceil(total / spacing)) + 1)
    targets = [total * i / (count - 1) for i in range(count)]
    resampled, segment = [], 0
    for target in targets:
        while segment < len(points) - 2 and progress[segment + 1] < target:
            segment += 1
        span = progress[segment + 1] - progress[segment]
        u = 0.0 if span <= 0.0 else min(1.0, max(0.0, (target - progress[segment]) / span))
        a, b = points[segment], points[segment + 1]
        point = copy.deepcopy(a)
        point.positions = [x + u * (y - x) for x, y in zip(a.positions, b.positions)]
        point.velocities = [0.0] * len(point.positions)
        point.accelerations = [0.0] * len(point.positions)
        ta = a.time_from_start.sec + a.time_from_start.nanosec * 1e-9
        tb = b.time_from_start.sec + b.time_from_start.nanosec * 1e-9
        t = ta + u * (tb - ta)
        point.time_from_start.sec, point.time_from_start.nanosec = divmod(
            round(t * 1e9), 1_000_000_000,
        )
        resampled.append(point)
    resampled[0].positions = list(points[0].positions)
    resampled[-1].positions = list(points[-1].positions)
    trajectory.joint_trajectory.points = resampled
    return targets
