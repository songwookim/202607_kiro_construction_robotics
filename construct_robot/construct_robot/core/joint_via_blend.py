"""One joint move through several postures without stopping at them (operator 2026-11-24: "구분동작 없이
interpolation까지").

The H-beam sequence moves 3G reference -> 1G reference -> cleaner start (and Initial pose -> reference ...) one
posture at a time: each joint line ends at rest. Here the legs are superposed smoothsteps: leg i is the straight
joint line q_i -> q_i+1 timed like a single move (straight_joint_retime: v / a / jerk peaks at velocity_scale x the
limits), and it starts while leg i-1 is still finishing (OVERLAP x the shorter leg). The sum is continuous in
position, velocity and acceleration, starts and ends at rest and ends exactly at the last posture; the intermediate
postures are passed near (the corner is rounded), not through. The whole profile is then stretched uniformly until
its sampled v / a / jerk peaks are within velocity_scale x the limits. Pure math: the node checks the samples for
collisions and joint limits before it executes them.
"""

import math

import numpy as np

from construct_robot.core.trajectory_limits import DERIVATIVES, _SMOOTHSTEP_PEAKS

OVERLAP = 0.4               # a leg starts this fraction of the shorter neighbouring leg before the previous one ends
MIN_LEG_RAD = 1e-4          # a posture closer than this (every joint) to the previous one is dropped
PEAK_SAMPLE_S = 0.002       # the v / a / jerk peaks are taken on this grid


def _leg_duration(delta, limits, velocity_scale):
    duration = 0.0
    for joint_delta, joint in zip(np.abs(delta), limits):
        for order, (peak, key) in enumerate(zip(_SMOOTHSTEP_PEAKS, DERIVATIVES), 1):
            limit = float(joint[key]) * velocity_scale
            if not math.isfinite(limit) or limit <= 0.0:
                raise ValueError(f"Invalid joint {key} limit")
            duration = max(duration, (peak * float(joint_delta) / limit) ** (1.0 / order))
    return duration


class BlendedJointPath:
    """waypoints [start (the robot now, at rest), via..., goal]; limits [{velocity, acceleration, jerk}] per joint."""

    def __init__(self, waypoints, limits, velocity_scale, overlap=OVERLAP):
        if not 0.0 < float(velocity_scale) <= 1.0:
            raise ValueError("Velocity scale must be in (0, 1]")
        if not 0.0 <= float(overlap) < 1.0:
            raise ValueError("Overlap must be in [0, 1)")
        points = [np.asarray(waypoints[0], float)]
        for q in waypoints[1:]:
            q = np.asarray(q, float)
            if q.shape != points[0].shape:
                raise ValueError("Every posture needs the same joints")
            if np.max(np.abs(q - points[-1])) >= MIN_LEG_RAD:
                points.append(q)
        if not all(np.all(np.isfinite(q)) for q in points):
            raise ValueError("Postures must be finite")
        if len(points) < 2:
            raise ValueError("Nothing to move: every posture is the start")
        self.waypoints = points
        self.deltas = [b - a for a, b in zip(points, points[1:])]
        durations = [_leg_duration(d, limits, float(velocity_scale)) for d in self.deltas]
        starts = [0.0]
        for before, after in zip(durations, durations[1:]):
            starts.append(starts[-1] + before - float(overlap) * min(before, after))
        self.starts, self.durations = np.asarray(starts), np.asarray(durations)
        # uniform stretch: the overlapping legs add up, keep the sum within the scaled limits
        scale = np.asarray([[float(j[key]) * float(velocity_scale) for key in DERIVATIVES] for j in limits])
        stretch = 1.0
        for _attempt in range(3):
            grid = np.arange(0.0, self.duration + PEAK_SAMPLE_S, PEAK_SAMPLE_S)
            _q, v, a, jerk = self._evaluate(grid, jerk=True)
            ratio = max(1.0, *(float(np.max(np.max(np.abs(x), axis=0) / scale[:, k])) ** (1.0 / (k + 1))
                               for k, x in enumerate((v, a, jerk))))
            if ratio <= 1.0 + 1e-6:
                break
            ratio *= 1.0 + 1e-3
            self.starts, self.durations = self.starts * ratio, self.durations * ratio
            stretch *= ratio
        self.stretch = stretch

    @property
    def duration(self):
        return float(self.starts[-1] + self.durations[-1])

    def _evaluate(self, times, jerk=False):
        t = np.asarray(times, float)[:, None]
        q = np.repeat(self.waypoints[0][None, :], len(t), axis=0)
        v, a, j = np.zeros_like(q), np.zeros_like(q), np.zeros_like(q)
        for start, duration, delta in zip(self.starts, self.durations, self.deltas):
            u = np.clip((t - start) / duration, 0.0, 1.0)
            inside = ((t > start) & (t < start + duration)).astype(float)
            q += (10 * u**3 - 15 * u**4 + 6 * u**5) * delta
            v += inside * (30 * u**2 - 60 * u**3 + 30 * u**4) / duration * delta
            a += inside * (60 * u - 180 * u**2 + 120 * u**3) / duration**2 * delta
            if jerk:
                j += inside * (60 - 360 * u + 360 * u**2) / duration**3 * delta
        return (q, v, a, j) if jerk else (q, v, a)

    def sample(self, dt=0.02):
        """(times, positions, velocities, accelerations), dt apart, the last sample at the end (the goal, at rest)."""
        count = max(2, int(math.ceil(self.duration / dt)) + 1)
        times = np.linspace(0.0, self.duration, count)
        q, v, a = self._evaluate(times)
        q[-1], v[-1], a[-1] = self.waypoints[-1], 0.0, 0.0
        v[0], a[0] = 0.0, 0.0
        return times, q, v, a

    def check_positions(self, max_step_rad=math.radians(1.0)):
        """Postures along the path, no joint more than max_step_rad from the next (for the collision check)."""
        count, step = 64, None
        while True:
            q, _v, _a = self._evaluate(np.linspace(0.0, self.duration, count))
            step = float(np.max(np.abs(np.diff(q, axis=0))))
            if step <= max_step_rad or count > 200000:
                return q
            count = int(count * step / max_step_rad * 1.1) + 2

    def corner_miss_rad(self):
        """Per via posture: the closest the path comes to it (largest joint gap)."""
        q = self.check_positions(math.radians(0.2))
        return [float(np.min(np.max(np.abs(q - via), axis=1))) for via in self.waypoints[1:-1]]
