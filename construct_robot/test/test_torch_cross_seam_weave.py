import math

from geometry_msgs.msg import Pose
import pytest

from construct_robot.core.cartesian_path_common import torch_cross_seam_weave_direction


def _pose(xyz, quat_xyzw):
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = xyz
    q = pose.orientation
    q.x, q.y, q.z, q.w = quat_xyzw
    return pose


def test_vertical_seam_weaves_across_the_plate_not_in_and_out():
    # torch along World +Y (into a plate standing in the XZ plane): rotate tool z (0,0,1) to +Y about -X
    s = math.sqrt(0.5)
    quat = (-s, 0.0, 0.0, s)
    start, goal = _pose((0.0, 0.0, 0.8), quat), _pose((0.0, 0.0, 1.0), quat)
    direction = torch_cross_seam_weave_direction(start, goal)
    assert abs(direction[0]) == pytest.approx(1.0)
    assert direction[1] == pytest.approx(0.0, abs=1e-9) and direction[2] == pytest.approx(0.0, abs=1e-9)


def test_positive_amplitude_stays_on_the_tool_y_side():
    s = math.sqrt(0.5)
    quat = (-s, 0.0, 0.0, s)                     # tool z -> World +Y, tool y -> World -Z
    start, goal = _pose((0.0, 0.0, 0.0), quat), _pose((1.0, 0.0, 0.0), quat)   # seam along World X
    direction = torch_cross_seam_weave_direction(start, goal)
    assert direction == pytest.approx((0.0, 0.0, -1.0), abs=1e-9)


def test_a_torch_along_the_seam_has_no_weave_plane():
    start, goal = _pose((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)), _pose((0.0, 0.0, 0.1), (0.0, 0.0, 0.0, 1.0))
    with pytest.raises(ValueError):
        torch_cross_seam_weave_direction(start, goal)


def test_3g_start_touch_searches_along_the_torch_axis_not_world_down():
    from construct_robot.application.scan_start_touch import START_TOUCH, search_up, torch_axis_policy
    s = math.sqrt(0.5)
    orientation = _pose((0.0, 0.0, 0.0), (-s, 0.0, 0.0, s)).orientation       # torch along World +Y
    policy = torch_axis_policy(START_TOUCH, orientation)
    assert search_up(policy) == pytest.approx([0.0, -1.0, 0.0], abs=1e-9)   # the wire searches toward +Y
    assert "search_up_world" not in START_TOUCH


def test_3g_circle_weave_stays_in_the_seam_and_transverse_plane():
    import numpy as np
    from construct_robot.core.cartesian_path_common import circular_weaving_from_path, weld_weave_geometry
    s = math.sqrt(0.5)
    quat = (-s, 0.0, 0.0, s)                                   # torch along World +Y
    start, goal = _pose((0.0, 0.0, 0.8), quat), _pose((0.0, 0.0, 0.84), quat)   # vertical seam
    across = torch_cross_seam_weave_direction(start, goal)
    points = circular_weaving_from_path([start, goal], 0.003, 4, 16, radial_vector=across, plane="travel")
    xyz = np.array([[p.position.x, p.position.y, p.position.z] for p in points])
    assert np.allclose(xyz[:, 1], 0.0, atol=1e-12)                 # never along the torch (no pressing)
    assert np.max(np.abs(xyz[:, 0])) == pytest.approx(0.003, rel=1e-3)
    old = circular_weaving_from_path([start, goal], 0.003, 4, 16, radial_vector=across)
    assert np.max(np.abs([p.position.y for p in old])) > 0.0029   # the cross-section circle presses
    pts, _holds, _cycles, _pitch = weld_weave_geometry(start, goal, "circle", 3.0, 10.0, "tool_y",
                                                       transverse_vector=across, circle_plane="travel")
    assert np.allclose([p.position.y for p in pts], 0.0, atol=1e-12)


def test_3g_groove_weaves_parallel_to_the_groove_bottom_when_a_3g_scan_is_loaded():
    """Operator 2026-11-08: in the groove the torch leans 22.5 deg from the plate normal; the weave runs across the
    seam in the scanned plate plane (parallel to the groove bottom), on the same +A side as the torch-perpendicular
    rule; a fillet (no 3G four-pass result loaded) keeps the torch-perpendicular weave."""
    import numpy as np
    from types import SimpleNamespace
    from construct_robot.gui.weld_action_gui import WeldActionGui
    tilt = math.radians(22.5)
    # torch +Z toward the work: into the plate (-Y) leaning toward -X; seam vertical
    z_axis = np.array([-math.sin(tilt), -math.cos(tilt), 0.0])
    x_axis = np.array([0.0, 0.0, 1.0])
    y_axis = np.cross(z_axis, x_axis)
    R = np.c_[x_axis, y_axis, z_axis]
    w = math.sqrt(1.0 + R[0, 0] + R[1, 1] + R[2, 2]) / 2.0
    quat = ((R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w)
    endpoints = SimpleNamespace(start=_pose((0.0, -1.8, 0.89), quat), goal=_pose((0.0, -1.8, 1.09), quat))
    logs = []
    host = SimpleNamespace(sensed_weave_transverse_vector=lambda: None, log=logs.append,
                           _scanned_3g_plate_normal=lambda: ([0.0, 1.0, 0.0], "test"))
    plane = np.array(WeldActionGui._weld_weave_vector(host, endpoints, True, False, "3G"))
    torch_perp = np.array(torch_cross_seam_weave_direction(endpoints.start, endpoints.goal))
    assert abs(plane @ [0.0, 1.0, 0.0]) < 1e-12 and abs(plane @ [0.0, 0.0, 1.0]) < 1e-12   # in the bottom plane
    assert plane @ torch_perp == pytest.approx(math.cos(tilt), abs=1e-9)                       # same +A side
    assert "plate plane" in logs[-1] and "22.5 deg" in logs[-1]
    host._scanned_3g_plate_normal = lambda: (None, None)                                          # fillet: as before
    np.testing.assert_allclose(WeldActionGui._weld_weave_vector(host, endpoints, True, False, "3G"), torch_perp)


def test_3g_plate_normal_without_a_loaded_four_pass_comes_from_the_task_folder(tmp_path):
    """2026-11-08 12:53: welding taught 3G start / end with no four-pass loaded wove torch-perpendicular (22.5 deg out
    of the groove bottom); the plate normal now comes from the task's 3G four-pass folder."""
    import yaml
    from types import SimpleNamespace
    from construct_robot.application import scan_four_pass
    from construct_robot.gui.weld_action_gui import WeldActionGui
    folder = tmp_path / "scan_four_pass_x_3G"
    folder.mkdir()
    (folder / "pass_1.yaml").write_text(yaml.safe_dump({"generated_from": {"weld_position": "3G"},
                                                        "weave_geometry": {"normal_world": [0.07, 0.997, -0.01]}}))
    assert scan_four_pass.four_pass_plate_normal(folder) == [0.07, 0.997, -0.01]
    host = SimpleNamespace(four_pass_loaded_folder=None, four_pass_references={},
                           four_pass_folder=SimpleNamespace(get=lambda: str(folder)))
    normal, source = WeldActionGui._scanned_3g_plate_normal(host)
    assert normal == [0.07, 0.997, -0.01] and source == folder.name
    one_g = tmp_path / "scan_four_pass_y"
    one_g.mkdir()
    (one_g / "pass_1.yaml").write_text(yaml.safe_dump({"weave_geometry": {"normal_world": [0.0, 0.0, 1.0]}}))
    host.four_pass_folder = SimpleNamespace(get=lambda: str(one_g))
    import unittest.mock as um
    with um.patch.object(scan_four_pass, "latest_four_pass_dir", lambda position="1G": None):
        assert WeldActionGui._scanned_3g_plate_normal(host) == (None, None)          # a 1G folder is never used
