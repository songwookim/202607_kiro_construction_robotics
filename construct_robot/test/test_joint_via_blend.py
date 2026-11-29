"""Blended joint move through via postures (operator 2026-11-24 "구분동작 없이 interpolation")."""

import math

import numpy as np
import pytest

from construct_robot.core.joint_via_blend import BlendedJointPath, _leg_duration
from construct_robot.core.trajectory_limits import straight_joint_retime

LIMITS = [{"velocity": 2.094, "acceleration": 0.5, "jerk": 2.0}] * 3 + [
    {"velocity": 3.141, "acceleration": 0.75, "jerk": 3.0}] * 3
REF_3G = np.radians([276.0, 65.9, 134.9, 7.9, -112.6, -81.9])
REF_1G = np.radians([279.6, 21.3, 130.4, -106.9, -31.9, 44.4])
START = np.radians([298.3, 20.8, 122.3, -249.9, -18.5, 190.8])


def _peaks(path):
    times, q, v, a = path.sample(0.002)
    jerk = np.gradient(a, times, axis=0)
    return q, v, a, jerk


@pytest.mark.parametrize("scale", [0.1, 0.3, 1.0])
def test_the_blend_starts_and_ends_at_rest_at_the_postures_within_the_scaled_limits(scale):
    path = BlendedJointPath([REF_3G, REF_1G, START], LIMITS, scale)
    times, q, v, a = path.sample()
    assert np.allclose(q[0], REF_3G) and np.array_equal(q[-1], START)
    assert not v[0].any() and not v[-1].any() and not a[-1].any()
    _q, v, a, _j = _peaks(path)
    for k, joint in enumerate(LIMITS):
        assert np.max(np.abs(v[:, k])) <= joint["velocity"] * scale * 1.001
        assert np.max(np.abs(a[:, k])) <= joint["acceleration"] * scale * 1.01
    single = sum(_leg_duration(b - a_, LIMITS, scale) for a_, b in ((REF_3G, REF_1G), (REF_1G, START)))
    assert path.duration < single                                   # no stop at the 1G reference
    assert max(path.corner_miss_rad()) < math.radians(5.0)         # but it passes close by
    _q, v_mid, _a = path._evaluate([path.starts[1]])
    assert np.max(np.abs(v_mid)) > 0.0                             # still moving at the via


def test_a_single_leg_is_the_straight_smoothstep_move():
    path = BlendedJointPath([REF_3G, REF_1G], LIMITS, 0.3)
    times, *_ = straight_joint_retime([REF_3G, REF_1G], LIMITS, 0.3)
    assert path.duration == pytest.approx(times[-1], rel=1e-6) and path.stretch == 1.0


def test_check_positions_are_dense_and_repeated_postures_are_dropped():
    path = BlendedJointPath([REF_3G, REF_3G + 1e-6, REF_1G, START], LIMITS, 0.3)
    assert len(path.waypoints) == 3
    q = path.check_positions(math.radians(2.0))
    assert np.max(np.abs(np.diff(q, axis=0))) <= math.radians(2.0)
    with pytest.raises(ValueError):
        BlendedJointPath([REF_3G, REF_3G], LIMITS, 0.3)
    with pytest.raises(ValueError):
        BlendedJointPath([REF_3G, REF_1G], LIMITS, 0.0)


def test_a_reversal_at_the_via_stays_within_the_limits():
    """Out and straight back (J4 +90 then -90 deg): the overlapping legs cancel instead of adding up."""
    back = REF_1G.copy()
    out = REF_1G + np.radians([0, 0, 0, 90, 0, 0])
    path = BlendedJointPath([REF_1G, out, back], LIMITS, 0.5)
    _q, v, a, _j = _peaks(path)
    assert np.max(np.abs(v[:, 3])) <= 3.141 * 0.5 * 1.001 and np.max(np.abs(a[:, 3])) <= 0.75 * 0.5 * 1.01


def _node(valid=lambda q: True, moved=0.0):
    import threading
    from types import SimpleNamespace
    from construct_robot.nodes.weld_runtime_node import WeldGuiNode
    node = WeldGuiNode.__new__(WeldGuiNode)
    names = [f"right_manipulator_joint{i}" for i in range(1, 7)]
    reads = []

    class Lock:
        def __enter__(self):
            reads.append(1)
        def __exit__(self, *a):
            return False
    node.measured_joint_snapshot_lock = Lock()

    class Snapshots(dict):
        def get(self, arm):
            q = REF_3G + (moved if len(reads) > 1 else 0.0)
            return {"positions": dict(zip(names, q))}
    node.measured_joint_snapshots = Snapshots()
    node._moveit_joint_limits = lambda n: LIMITS
    node.checked = []

    def check(request):
        q = request.robot_state.joint_state.position
        node.checked.append(q)
        response = SimpleNamespace(valid=valid(q), contacts=[])
        return SimpleNamespace(result=lambda: response, add_done_callback=lambda cb: cb(None))

    node.state_validity_client = SimpleNamespace(wait_for_service=lambda **_: True, call_async=check)
    node.sent = []
    node._send_action_goal_and_wait = lambda client, goal, text: node.sent.append(goal) or SimpleNamespace(
        error_code=SimpleNamespace(val=1))
    node.execute_trajectory_client = None
    node.ui = SimpleNamespace(post=lambda fn, text: None, log=None)
    return node, names


def test_the_node_checks_every_sample_then_sends_one_trajectory():
    node, names = _node()
    ok, text = node.run_blended_joint_path("right_manipulator", names, [REF_1G, START], 0.3, "t")
    assert ok is True and len(node.sent) == 1
    points = node.sent[0].trajectory.joint_trajectory.points
    assert np.allclose(points[0].positions, REF_3G) and np.allclose(points[-1].positions, START)
    assert len(node.checked) > 100


def test_the_node_does_not_move_when_a_sample_collides_or_the_arm_moved():
    node, names = _node(valid=lambda q: q[3] > math.radians(-150))
    ok, text = node.run_blended_joint_path("right_manipulator", names, [REF_1G, START], 0.3, "t")
    assert ok is None and "collision" in text and not node.sent
    node, names = _node(moved=0.01)
    ok, text = node.run_blended_joint_path("right_manipulator", names, [REF_1G, START], 0.3, "t")
    assert ok is None and "moved" in text and not node.sent
    node, names = _node()
    assert node.run_blended_joint_path("right_manipulator", names, [START], 0.3, "t")[0] is None
