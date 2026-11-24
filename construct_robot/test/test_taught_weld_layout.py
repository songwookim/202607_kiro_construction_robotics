from geometry_msgs.msg import Pose
import pytest

from construct_robot.application.weld_sequence_builder import validate_taught_weld_layout


def _entry(x, y, z, quat=(0.263, 0.765, -0.549, -0.21)):
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = float(x), float(y), float(z)
    pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = (float(v) for v in quat)
    return ("right_manipulator", (), (), pose)


def _poses(start=(-0.033, -1.835, 0.875)):
    return {"weld_start": _entry(*start), "weld_start_wait": _entry(-0.030, -1.831, 0.875),
            "weld_end": _entry(-0.034, -1.835, 0.913), "weld_goal_wait": _entry(-0.027, -1.829, 0.913)}


def test_a_consistent_teaching_builds():
    validate_taught_weld_layout(_poses())


def test_a_start_saved_after_jogging_away_is_refused():
    with pytest.raises(ValueError, match="Reference TCP 1"):
        validate_taught_weld_layout(_poses(start=(-0.028, -1.610, 1.024)))      # the 16:41:59 stray I


def test_a_turned_start_is_refused_and_a_sensed_start_is_not_checked():
    poses = _poses()
    poses["weld_start"] = _entry(-0.033, -1.835, 0.875, quat=(0.0, 0.0, 0.0, 1.0))
    with pytest.raises(ValueError):
        validate_taught_weld_layout(poses)
    validate_taught_weld_layout(poses, start_is_sensed=True)
