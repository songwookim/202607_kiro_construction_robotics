"""Bound joint derivatives of the quintic splines sent to ros2_control."""

import copy
import math

import numpy as np

from construct_robot.core.cartesian_path_common import scale_trajectory_speed


DERIVATIVES = ("velocity", "acceleration", "jerk")
# Upper bound of CartesianPath.weave_acceleration_factor (multiple of the configured joint acceleration limit).
MAX_WEAVE_ACCELERATION_FACTOR = 3.0


def _polynomial_peak(coefficients):
    derivative = np.polynomial.polynomial.polyder(coefficients)
    roots = np.polynomial.polynomial.polyroots(derivative)
    samples = [0.0, 1.0]
    samples.extend(float(root.real) for root in roots
                   if abs(root.imag) < 1e-8 and 0.0 < root.real < 1.0)
    return max(abs(float(np.polynomial.polynomial.polyval(value, coefficients)))
               for value in samples)


def _polynomial_peaks(coefficients):
    """Extrema on [0, 1] for rows of ascending polynomial coefficients.

    Use the same derivative roots as polyroots, grouped by their exact degree.
    Batched companion eigenvalues avoid a Python/LAPACK call for every joint
    of every 8 ms knot. This is not a sampled or relaxed bound.
    """
    coefficients = np.asarray(coefficients, dtype=float)
    if not np.all(np.isfinite(coefficients)):
        raise ValueError("Non-finite spline coefficients")
    peaks = np.maximum(np.abs(coefficients[:, 0]), np.abs(np.sum(coefficients, axis=1)))
    derivative = coefficients[:, 1:] * np.arange(1, coefficients.shape[1])
    degree = np.max(np.where(derivative != 0.0, np.arange(derivative.shape[1]), 0), axis=1)
    for order in range(1, derivative.shape[1]):
        indices = np.flatnonzero(degree == order)
        if not len(indices):
            continue
        d = derivative[indices, :order + 1]
        if order == 1:
            roots = (-d[:, 0] / d[:, 1])[:, None].astype(complex)
        else:
            companion = np.zeros((len(indices), order, order))
            companion[:, np.arange(1, order), np.arange(order - 1)] = 1.0
            companion[:, :, -1] -= d[:, :-1] / d[:, -1, None]
            if not np.all(np.isfinite(companion)):
                raise ValueError("Non-finite spline root calculation")
            # Match numpy.polynomial.polynomial.polyroots' rotated companion.
            try:
                roots = np.linalg.eigvals(companion[:, ::-1, ::-1])
            except np.linalg.LinAlgError as error:
                raise ValueError("Spline root calculation did not converge") from error
        valid = (np.abs(roots.imag) < 1e-8) & (roots.real > 0.0) & (roots.real < 1.0)
        x = np.where(valid, roots.real, 0.0)
        values = np.zeros_like(x)
        for c in coefficients[indices].T[::-1]:
            values = values * x + c[:, None]
        peaks[indices] = np.maximum(peaks[indices], np.max(np.abs(values), axis=1))
    if not np.all(np.isfinite(peaks)):
        raise ValueError("Non-finite spline extrema")
    return peaks


def joint_spline_peaks(trajectory):
    """Exact segment extrema for position/velocity/acceleration quintic interpolation.

    Bounds include both sides of every knot, rather than only the derivatives
    stored at the waypoints. They describe the commanded spline, not measured
    robot tracking or the controller's bridge from its current state.
    """
    joint_trajectory = trajectory.joint_trajectory
    names = list(joint_trajectory.joint_names)
    points = joint_trajectory.points
    if not names or len(set(names)) != len(names) or len(points) < 2:
        raise ValueError("Joint spline needs unique joint names and at least two points")
    times = []
    for point in points:
        for field in (point.positions, point.velocities, point.accelerations):
            if len(field) != len(names) or not all(math.isfinite(value) for value in field):
                raise ValueError("Joint spline needs finite position, velocity and acceleration for every joint")
        stamp = point.time_from_start
        if stamp.sec < 0 or not 0 <= stamp.nanosec < 1_000_000_000:
            raise ValueError("Joint spline has an invalid timestamp")
        times.append(float(stamp.sec) + float(stamp.nanosec) * 1e-9)
    if any(second <= first for first, second in zip(times, times[1:])):
        raise ValueError("Joint spline timestamps must be strictly increasing")
    q = np.asarray([p.positions for p in points], float)
    v = np.asarray([p.velocities for p in points], float)
    a = np.asarray([p.accelerations for p in points], float)
    duration = np.diff(times)[:, None]
    position, velocity, acceleration = q[:-1], v[:-1] * duration, a[:-1] * duration ** 2 / 2.0
    pe = q[1:] - position - velocity - acceleration
    ve = v[1:] * duration - velocity - 2.0 * acceleration
    ae = a[1:] * duration ** 2 - 2.0 * acceleration
    coefficients = np.stack((position, velocity, acceleration,
                             10.0 * pe - 4.0 * ve + 0.5 * ae,
                             -15.0 * pe + 7.0 * ve - ae,
                             6.0 * pe - 3.0 * ve + 0.5 * ae), axis=-1)
    peaks = {name: {} for name in names}
    for order, derivative in enumerate(DERIVATIVES, 1):
        coefficients = coefficients[..., 1:] * np.arange(1, coefficients.shape[-1])
        values = _polynomial_peaks(coefficients.reshape(-1, coefficients.shape[-1]))
        values = values.reshape(len(points) - 1, len(names)) / duration ** order
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Non-finite {derivative}")
        for name, peak in zip(names, np.max(values, axis=0)):
            peaks[name][derivative] = float(peak)
    return peaks


def limit_trajectory_derivatives(trajectory, limits):
    """Uniformly stretch time to meet v/a/jerk bounds; return the stretch factor.

    One factor covers the entire path. Positions, derivative continuity and
    the relative TCP speed profile are preserved. Missing or invalid limits
    and malformed trajectories fail rather than bypassing the checks.
    """
    for name in trajectory.joint_trajectory.joint_names:
        for derivative in DERIVATIVES:
            limit = limits.get(name, {}).get(derivative)
            if (isinstance(limit, bool) or not isinstance(limit, (int, float))
                    or not math.isfinite(limit) or limit <= 0.0):
                raise ValueError(f"Missing or invalid {name} {derivative} limit")
    total_stretch = 1.0
    for _attempt in range(3):
        peaks = joint_spline_peaks(trajectory)
        stretch = max(
            [1.0] + [(values[derivative] / limits[name][derivative]) ** (1.0 / order)
                     for name, values in peaks.items()
                     for order, derivative in enumerate(DERIVATIVES, 1)]
        )
        if not math.isfinite(stretch):
            raise ValueError("Joint limits require a non-finite trajectory duration")
        if stretch <= 1.0 + 1e-9:
            return total_stretch
        stretch *= 1.0 + 1e-6
        scale_trajectory_speed(trajectory, 1.0 / stretch)
        total_stretch *= stretch
    raise ValueError("Unable to satisfy joint derivative limits after time scaling")


def speed_up_to_duration(trajectory, desired_duration_s, limits, acceleration_factor):
    """Shorten a leg the joint limits timed slower than ``desired_duration_s``; return the speed-up (>= 1).

    One uniform time compression k: velocity x k, acceleration x k^2, jerk x k^3. k stops at the desired duration,
    the velocity limit, ``acceleration_factor`` x the acceleration limit and acceleration_factor^1.5 x the jerk
    limit, measured on the exact spline peaks. A leg already at or under the desired duration is unchanged.
    """
    factor = float(acceleration_factor)
    if not math.isfinite(factor) or factor < 1.0:
        raise ValueError("Acceleration factor must be finite and >= 1")
    if not math.isfinite(desired_duration_s) or desired_duration_s <= 0.0:
        raise ValueError("Desired duration must be positive")
    points = trajectory.joint_trajectory.points
    duration = float(points[-1].time_from_start.sec) + float(points[-1].time_from_start.nanosec) * 1e-9
    if factor <= 1.0 or duration <= desired_duration_s * (1.0 + 1e-9):
        return 1.0
    bound = duration / desired_duration_s
    allowed = {"velocity": 1.0, "acceleration": factor, "jerk": factor ** 1.5}
    for name, values in joint_spline_peaks(trajectory).items():
        for order, derivative in enumerate(DERIVATIVES, 1):
            limit = limits.get(name, {}).get(derivative)
            if (isinstance(limit, bool) or not isinstance(limit, (int, float))
                    or not math.isfinite(limit) or limit <= 0.0):
                raise ValueError(f"Missing or invalid {name} {derivative} limit")
            if values[derivative] > 0.0:
                bound = min(bound, (allowed[derivative] * limit / values[derivative]) ** (1.0 / order))
    speedup = bound / (1.0 + 1e-6)
    if speedup <= 1.0:
        return 1.0
    for point in points:
        seconds = (float(point.time_from_start.sec) + float(point.time_from_start.nanosec) * 1e-9) / speedup
        point.time_from_start.sec, point.time_from_start.nanosec = divmod(int(round(seconds * 1e9)), 1_000_000_000)
        point.velocities = [value * speedup for value in point.velocities]
        point.accelerations = [value * speedup * speedup for value in point.accelerations]
    return speedup


# smoothstep s(u) = 10u^3 - 15u^4 + 6u^5: peak |s'|, |s''|, |s'''| on u in [0, 1]
_SMOOTHSTEP_PEAKS = (1.875, 10.0 / math.sqrt(3.0), 60.0)


def straight_joint_retime(positions, limits, velocity_scale, collinear_tol_rad=1e-3, dt=0.02):
    """Retime a joint-space line to the requested speed fraction.

    ``positions`` lists the planned waypoints (first = start, last = goal).
    Returns ``(times, positions, velocities, accelerations)`` for one smoothstep
    segment whose v/a/jerk peaks are at most ``velocity_scale`` times ``limits``,
    or ``None`` when the planned path leaves the start-goal line (so the
    planner's own timing must be kept). The geometry is unchanged: only a
    path that is already that line is retimed.
    """
    if not 0.0 < velocity_scale <= 1.0 or len(positions) < 2:
        return None
    path = np.asarray(positions, dtype=float)
    start, goal = path[0], path[-1]
    delta = goal - start
    span = float(np.linalg.norm(delta))
    if span < 1e-6:
        return None
    direction = delta / span
    offsets = path - start
    along = offsets @ direction
    if float(np.max(np.linalg.norm(offsets - np.outer(along, direction), axis=1))) > collinear_tol_rad:
        return None
    if np.any(np.diff(along) < -collinear_tol_rad):
        return None
    duration = 0.0
    for index, joint_delta in enumerate(np.abs(delta)):
        joint = limits[index]
        for order, (peak, key) in enumerate(zip(_SMOOTHSTEP_PEAKS, DERIVATIVES), 1):
            limit = float(joint[key]) * velocity_scale
            if not math.isfinite(limit) or limit <= 0.0:
                raise ValueError(f"Invalid joint {key} limit")
            duration = max(duration, (peak * joint_delta / limit) ** (1.0 / order))
    count = max(2, int(math.ceil(duration / dt)) + 1)
    times = np.linspace(0.0, duration, count)
    u = times / duration
    s = 10 * u**3 - 15 * u**4 + 6 * u**5
    ds = (30 * u**2 - 60 * u**3 + 30 * u**4) / duration
    dds = (60 * u - 180 * u**2 + 120 * u**3) / duration**2
    return (times, start + np.outer(s, delta), np.outer(ds, delta), np.outer(dds, delta))


# The RB Servo-J chain (t1 0.04 s, gain 0.5, low-pass alpha 0.2 at 125 Hz; rbpodo_hardware robot.hpp) makes the
# measured joints follow the JTC command like a first-order lag: tau 76.8 +- 0.1 ms over 1026 samples (Hongik
# monitor 2026-11-07; lag-compensated residual 0.44 mrad vs 3.15 mrad raw). A weave with dwells is the motion it
# hurts: 2026-11-08 a +/-2.1 mm 3G weave reached +/-1.8 mm and its 0.30 / 0.25 s dwells measured 0.17 / 0.13 s.
SERVO_LAG_TAU_S = 0.077
# KIRO right arm, identified 2026-11-08 13:48 (3G weave, the led command recorded from /display_planned_path vs the
# measured /joint_states at 125 Hz; first-order fits rms 0.04-0.13 mrad; the uncompensated 13:37 run gives the same):
# joint1..6 [s]. joint5 barely moved (0.3 mrad) - its fit (0.245) is not used; 0.12 like the others.
SERVO_LAG_TAU_PER_JOINT_S = (0.135, 0.12, 0.115, 0.12, 0.12, 0.165)


def _seconds(duration):
    return duration.sec + duration.nanosec * 1e-9


def servo_lag_lead(trajectory, tau_s=SERVO_LAG_TAU_S, dt=None):
    """Pre-compensate the first-order Servo-J lag in place so the lagged robot follows the planned q(t).

    The spline is resampled every dt (the 125 Hz controller / Servo-J period) and replaced by the exact inverse of
    the zero-order-hold lag (first_order_lag): u[k] = q[k] + (q[k+1] - q[k]) / alpha, alpha = 1 - exp(-dt / tau),
    ~ q + (tau + dt / 2) q'. The lag of u reproduces the planned samples exactly (2026-11-08 13:36: a per-knot
    q + tau q' lead left the modelled robot 21 % above the plan's acceleration). Knot velocities / accelerations are
    finite differences of u; the first and last samples are the planned start / end at rest, the command
    delayed one period (the plan then ends dt later). Returns the largest joint change [rad]."""
    dt = SERVO_PERIOD_S if dt is None else float(dt)
    points = trajectory.joint_trajectory.points
    if len(points) < 2:
        return 0.0
    tau = _tau_vector(tau_s, len(points[0].positions))
    if not np.any(tau > 0.0):
        return 0.0
    t_end = _seconds(points[-1].time_from_start)
    grid, q = sample_joint_spline(trajectory, dt)
    if t_end - grid[-1] > 1e-9:
        grid = np.append(grid, t_end)
        q = np.vstack([q, np.asarray(points[-1].positions, float)])
    alpha = _alpha(tau, dt)
    u = q.copy()
    u[:-1] = q[:-1] + (q[1:] - q[:-1]) / alpha
    # the first point stays the start state (MoveIt's start-state check): the command is sent one servo period later,
    # so the lagged robot follows the plan delayed by dt (SERVO_LAG_LEAD_DELAY_SAMPLES) - exactly, in the model
    grid = np.concatenate([grid[:1], grid + dt])
    u = np.vstack([q[:1], u])
    v = np.gradient(u, grid, axis=0)
    a = np.gradient(v, grid, axis=0)
    v[0] = v[-1] = 0.0
    a[0] = a[-1] = 0.0
    template = points[0]
    new_points = []
    for ti, ui, vi, ai in zip(grid, u, v, a):
        point = copy.deepcopy(template)
        point.positions = [float(x) for x in ui]
        point.velocities = [float(x) for x in vi]
        point.accelerations = [float(x) for x in ai]
        point.effort = []
        ns = int(round(ti * 1e9))
        point.time_from_start.sec, point.time_from_start.nanosec = divmod(ns, 1_000_000_000)
        new_points.append(point)
    trajectory.joint_trajectory.points = new_points
    return float(np.max(np.abs(u[1:] - q)))


SERVO_PERIOD_S = 0.008          # RB Servo-J command period (125 Hz)
SERVO_LAG_LEAD_DELAY_SAMPLES = 1


def sample_joint_spline(trajectory, dt=SERVO_PERIOD_S):
    """(times, positions [samples x joints]) of the quintic knot spline (as joint_spline_peaks) every dt seconds."""
    points = trajectory.joint_trajectory.points
    n = len(trajectory.joint_trajectory.joint_names)
    t = np.array([_seconds(p.time_from_start) for p in points])
    if len(points) < 2 or np.any(np.diff(t) <= 0.0):
        raise ValueError("Joint spline needs at least two points with increasing times")
    q = np.array([list(p.positions) for p in points], float)
    v = np.array([list(p.velocities) if len(p.velocities) == n else [0.0] * n for p in points], float)
    a = np.array([list(p.accelerations) if len(p.accelerations) == n else [0.0] * n for p in points], float)
    grid = np.arange(t[0], t[-1] + 1e-12, dt)
    segment = np.clip(np.searchsorted(t, grid, side="right") - 1, 0, len(t) - 2)
    h = (t[segment + 1] - t[segment])[:, None]
    s = ((grid - t[segment])[:, None]) / h
    p0, v0, a0 = q[segment], v[segment] * h, a[segment] * h ** 2 / 2.0
    pe = q[segment + 1] - p0 - v0 - a0
    ve = v[segment + 1] * h - v0 - 2.0 * a0
    ae = a[segment + 1] * h ** 2 - 2.0 * a0
    c3 = 10.0 * pe - 4.0 * ve + 0.5 * ae
    c4 = -15.0 * pe + 7.0 * ve - ae
    c5 = 6.0 * pe - 3.0 * ve + 0.5 * ae
    return grid, p0 + s * (v0 + s * (a0 + s * (c3 + s * (c4 + s * c5))))


def _tau_vector(tau_s, joints):
    """tau_s (one value or one per joint) -> per-joint array; each 0..0.3 s (0: that joint is not led)."""
    tau = np.atleast_1d(np.asarray(tau_s, float))
    if tau.size == 1:
        tau = np.full(joints, float(tau[0]))
    if tau.size != joints or not np.all(np.isfinite(tau)) or np.any((tau < 0.0) | (tau > 0.3)):
        raise ValueError(f"servo lag tau must be one value or {joints} values, each 0..0.3 s")
    return tau


def _alpha(tau, dt):
    """Per-joint zero-order-hold step of the lag; 1 (no lag) for tau 0."""
    return np.array([1.0 - math.exp(-dt / t) if t > 0.0 else 1.0 for t in tau])


def first_order_lag(samples, dt, tau_s, initial=None):
    """The output of a first-order lag (time constant tau_s: one value or one per joint, exact zero-order-hold step)
    to samples [n x joints], starting at rest on `initial` (default: the first sample)."""
    alpha = _alpha(_tau_vector(tau_s, samples.shape[1]), dt)
    out = np.empty_like(samples)
    out[0] = samples[0] if initial is None else initial
    for i in range(1, len(samples)):
        out[i] = out[i - 1] + alpha * (samples[i - 1] - out[i - 1])
    return out


def servo_lag_check(planned, commanded, tau_s=SERVO_LAG_TAU_S, dt=SERVO_PERIOD_S):
    """The robot motion a first-order Servo-J lag makes of `commanded`, against `planned` (the trajectory the planner
    bounded): {"realized": {joint: {velocity, acceleration}}, "planned": {...}} finite-difference peaks every dt, and
    the largest joint tracking error [rad] of the lagged planned / lagged commanded trajectory vs planned."""
    names = list(planned.joint_trajectory.joint_names)
    _t, q = sample_joint_spline(planned, dt)
    _t2, c = sample_joint_spline(commanded, dt)
    # servo_lag_lead sends the command one period late: the robot should follow the plan delayed by that period
    ref = np.vstack([q[:1]] * SERVO_LAG_LEAD_DELAY_SAMPLES + [q])
    m = min(len(ref), len(c))
    ref, c = ref[:m], c[:m]
    realized = first_order_lag(c, dt, tau_s, initial=q[0])                # the robot at rest on the start
    raw = first_order_lag(q, dt, tau_s)

    def peaks(x):
        v = np.diff(x, axis=0) / dt
        a = np.diff(v, axis=0) / dt
        return {name: {"velocity": float(np.max(np.abs(v[:, j]))) if len(v) else 0.0,
                       "acceleration": float(np.max(np.abs(a[:, j]))) if len(a) else 0.0}
                for j, name in enumerate(names)}
    return {"realized": peaks(realized), "planned": peaks(q),
            "error_lead_rad": float(np.max(np.abs(realized - ref))), "error_raw_rad": float(np.max(np.abs(raw - q)))}


# The lagged robot of a leading command reproduces the planned (limit-bounded) trajectory up to the 8 ms
# discretization of the lag model: its finite-difference peaks may exceed the limits by this fraction.
SERVO_LAG_REALIZED_TOLERANCE = 0.10


# MoveIt's Cartesian service collapses a path whose joint motion is below its time parameterization's resolution
# (~1 mrad) into one point at t = 0 (2026-11-08 14:13: a 1.4 mm weave leg). Such a leg is rebuilt from IK knots.
SHORT_PATH_MAX_LENGTH_M = 0.005
# The rebuilt leg starts at the start state; its first waypoint may sit this far from it (2026-11-08 19:33: the
# smooth stop after the start touch left the TCP 0.2 mm off the touch-corrected START, the wrist > 1 mrad).
SHORT_PATH_START_OFFSET_MAX_M = 0.002


def _natural_cubic(x, y):
    """Second derivatives of the natural cubic spline through (x, y[:, joints]) (x strictly increasing)."""
    n = len(x)
    m = np.zeros_like(y)
    if n < 3:
        return m
    h = np.diff(x)
    A = np.zeros((n - 2, n - 2))
    rhs = np.zeros((n - 2, y.shape[1]))
    for i in range(1, n - 1):
        if i > 1:
            A[i - 1, i - 2] = h[i - 1]
        A[i - 1, i - 1] = 2.0 * (h[i - 1] + h[i])
        if i < n - 2:
            A[i - 1, i] = h[i]
        rhs[i - 1] = 6.0 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])
    m[1:-1] = np.linalg.solve(A, rhs)
    return m


def _cubic_eval(x, y, m, s):
    """(value, d/ds, d2/ds2) of the natural cubic spline at s."""
    k = np.clip(np.searchsorted(x, s, side="right") - 1, 0, len(x) - 2)
    h = (x[k + 1] - x[k])[:, None]
    a, b = (x[k + 1][:, None] - s[:, None]) / h, (s[:, None] - x[k][:, None]) / h
    value = a * y[k] + b * y[k + 1] + ((a ** 3 - a) * m[k] + (b ** 3 - b) * m[k + 1]) * h ** 2 / 6.0
    d1 = (y[k + 1] - y[k]) / h + (-(3 * a ** 2 - 1) * m[k] + (3 * b ** 2 - 1) * m[k + 1]) * h / 6.0
    d2 = a * m[k] + b * m[k + 1]
    return value, d1, d2


def smoothstep_knot_path(knots, knot_lengths, duration_s, dt=SERVO_PERIOD_S, limits=None):
    """(times, positions, velocities, accelerations) along joint knots [k x joints] (the first = the start state):
    a natural cubic spline through the knots by cumulative Cartesian length (smooth, no kinks), traversed with a
    quintic smoothstep 0 -> 1 (at rest at both ends). With limits [joints] of {"velocity", "acceleration"} the
    duration grows until both hold (like MoveIt's time-optimal legs; jerk is not bounded there either)."""
    q = np.asarray(knots, float)
    lengths = np.asarray(knot_lengths, float)
    if q.ndim != 2 or len(q) < 2 or len(lengths) != len(q) or lengths[0] != 0.0 or np.any(np.diff(lengths) <= 0.0):
        raise ValueError("knots need strictly increasing cumulative lengths starting at 0")
    if not math.isfinite(duration_s) or duration_s <= 0.0:
        raise ValueError("a short path needs a positive duration")
    m = _natural_cubic(lengths, q)
    total = lengths[-1]

    def build(duration):
        count = max(3, int(math.ceil(duration / dt)) + 1)
        times = np.linspace(0.0, duration, count)
        u = times / duration
        s = (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5) * total
        ds = (30 * u ** 2 - 60 * u ** 3 + 30 * u ** 4) * total / duration
        dds = (60 * u - 180 * u ** 2 + 120 * u ** 3) * total / duration ** 2
        value, d1, d2 = _cubic_eval(lengths, q, m, s)
        return times, value, d1 * ds[:, None], d2 * ds[:, None] ** 2 + d1 * dds[:, None]

    times, positions, velocities, accelerations = build(duration_s)
    if limits is not None:
        v_lim = np.array([float(l["velocity"]) for l in limits])
        a_lim = np.array([float(l["acceleration"]) for l in limits])
        factor = max(1.0, float(np.max(np.max(np.abs(velocities), axis=0) / v_lim)),
                     math.sqrt(float(np.max(np.max(np.abs(accelerations), axis=0) / a_lim))))
        if factor > 1.0:
            times, positions, velocities, accelerations = build(duration_s * factor * 1.001)
    velocities[0] = velocities[-1] = 0.0
    accelerations[0] = accelerations[-1] = 0.0
    return times, positions, velocities, accelerations
