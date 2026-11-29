from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from std_msgs.msg import Bool

from construct_robot.application import hbeam_p1_root, hbeam_root_touch


@pytest.fixture
def guard(monkeypatch):
    latch = Mock(is_set=False)
    guard = hbeam_root_touch.RootTouchGuard(Mock(), latch)

    def publish_output(active):
        guard._io_state(SimpleNamespace(connected=True, digital_out=[active]))
        guard._contact_state(Bool(data=False))

    publish_output(False)
    set_output = Mock(side_effect=publish_output)
    monkeypatch.setattr(guard, "_set_output", set_output)
    return guard, latch, set_output


def test_latches_the_rising_edge_even_if_contact_immediately_releases(guard):
    guard, latch, set_output = guard
    with guard:
        guard._contact_state(Bool(data=True))
        guard._contact_state(Bool(data=False))
    latch.fire.assert_called_once_with(guard.CONTACT, guard.SOURCE, t_trigger_ns=guard.stop_at_ns)
    assert set_output.call_args_list == [call(True), call(False)]


def test_rejects_contact_at_start_without_enabling_output(guard):
    guard, latch, set_output = guard
    guard._contact_state(Bool(data=True))
    with pytest.raises(RuntimeError, match="DI0 LOW"):
        with guard:
            pytest.fail("The guard must not start on a high input")
    latch.fire.assert_not_called()
    set_output.assert_not_called()


def test_preserves_touch_output_already_enabled_at_start(guard, monkeypatch):
    guard, latch, set_output = guard
    wait_low = guard._wait_low

    def fresh(since_ns, **kwargs):
        guard._io_state(SimpleNamespace(connected=True, digital_out=[True]))
        guard._contact_state(Bool(data=False))
        return wait_low(since_ns, **kwargs)

    monkeypatch.setattr(guard, "_wait_low", fresh)
    with guard:
        guard._contact_state(Bool(data=True))
    latch.fire.assert_called_once()
    set_output.assert_not_called()


def test_stops_when_the_fastech_connection_drops(guard):
    guard, latch, set_output = guard
    with guard:
        guard._io_state(SimpleNamespace(connected=False, digital_out=[]))
    latch.fire.assert_called_once()
    assert "unavailable" in latch.fire.call_args.args[0]
    assert set_output.call_args_list == [call(True), call(False)]


def test_rejects_failed_enable_readback_and_disables_again(guard):
    guard, latch, set_output = guard
    set_output.side_effect = [RuntimeError("enable timeout"), None]
    with pytest.raises(RuntimeError, match="enable timeout"):
        with guard:
            pytest.fail("The guard must not move after an unconfirmed output command")
    latch.fire.assert_not_called()
    assert set_output.call_args_list == [call(True), call(False)]


@pytest.mark.parametrize("edge, stationary, error, outcome", [
    (False, True, 0, "미검출"),
    (True, False, 0, "정지 미확인"),
    (True, True, .004, "4.00 mm 차이"),
    (True, True, 0, None),
])
def test_root_arrival_requires_contact_and_verified_rest(monkeypatch, edge, stationary, error, outcome):
    arrive = pytest.importorskip("hongik_scan_ros.lab_hbeam_arrive")
    guard_type = hbeam_root_touch.RootTouchGuard
    reason = guard_type.CONTACT if edge else None
    guard = MagicMock()
    guard.__enter__.return_value = SimpleNamespace(stop_reason=reason, stop_at_ns=4, CONTACT=guard_type.CONTACT,
                                                   SOURCE=guard_type.SOURCE, wait_for_sample_after_motion=Mock())
    monkeypatch.setattr(hbeam_root_touch, "RootTouchGuard", Mock(return_value=guard))
    session = arrive.Session.__new__(arrive.Session)
    session.plat = Mock()
    session.plat.latch.last = SimpleNamespace(reason=reason, source=guard_type.SOURCE)
    session.plat.verify_rest.return_value = {"at_rest": stationary}
    stopped_pose = np.eye(4)
    stopped_pose[2, 3] = -error
    session.plat.pose.latest_pose.return_value = stopped_pose
    session.plat.mj.goal_pose_tol_m = .001
    session.be = Mock()
    session.be.move_linear.return_value = Mock(t_send_ns=3, ok=not edge)
    session.be.await_stop_outcome.return_value = {"state": "completed"}
    session.v_line = .0005
    session.acc = .01
    session.T_ft = np.eye(4)
    session.log = {"root_touch": {"confirmed": False}, "moves": [], "configurations": {"arrival": [0]},
                   "target": {"wire_mm": 18, "wire_end_m": [0, 0, .018], "T_base_tcp_m": np.eye(4)}}
    session.joints = Mock(return_value=(None, Mock()))
    session.joints.return_value[1].tolist.return_value = [1]

    if outcome is not None:
        with pytest.raises(arrive.Stop) as stopped:
            session.run_root_touch(None, "descent")
        assert outcome in stopped.value.message
        assert not session.log["root_touch"]["confirmed"]
    else:
        session.run_root_touch(None, "descent")
        assert session.log["root_touch"]["confirmed"]
        assert session.log["configurations"]["arrival"] == [1]


def test_p1_uses_end_vertices_and_wire_seated_on_both_faces(monkeypatch):
    touch = pytest.importorskip("hongik_scan_ros.lab_hbeam_touch")
    faces = np.array([[1., 0, 0], [0, 0, 1.]])
    y = np.array([0, 1., 0])
    points = np.array([[.01, 0, .03], [.01, .20, .03]])
    planes = [{"faces": faces, "bounds": np.zeros((0, 3)), "inward": inward} for inward in (y, -y)]
    scan = dict(ends=("S", "E"), points_m=points, seat=dict(planes=planes, wire_radius_m=.0006))
    monkeypatch.setattr(touch, "scan_points", Mock(return_value=scan))
    measured = {"section_planes": {"bevel": {"part_id": "bevel"}, "floor": {"part_id": "backing"}}}
    R = Rotation.from_euler("y", -135, degrees=True).as_matrix()
    inputs = hbeam_p1_root.corner_targets(None, measured, {"start": R, "goal": R}, {"travel": "E->S"},
                                         np.array([0, 0, .018]))
    for name, index in (("start", 1), ("goal", 0)):
        entry = inputs[name]
        pose, turn = entry["poses"][0]
        assert turn == pytest.approx(0.0)
        assert entry["point"] == pytest.approx(points[index])
        assert entry["pieces"] == ["bevel", "backing"]
        centre = hbeam_p1_root.wire_position(pose, 18)
        expected = .0006 * np.sqrt(1 - (faces @ R[:, 2]) ** 2)
        assert faces @ (centre - points[index]) == pytest.approx(expected)


@pytest.mark.parametrize("station", [.0005, .1995])
def test_p1_wait_at_both_ends_comes_from_the_same_rotated_measured_opening(station):
    rotation = Rotation.from_euler("xyz", [6., 11., -26.], degrees=True).as_matrix()
    origin = np.array([.2, -1., .8])
    sections, along, normal = hbeam_p1_root.groove_sections({
        "centerline": {"u": rotation[:, 1], "n": rotation[:, 2]},
        "sections": [
            {key: rotation @ [x, y, z] + origin for key, x, z in (
                ("groove_top_m", 0., .010), ("bevel_root_m", .0056, 0.),
                ("square_root_m", .0112, 0.))}
            for y in (0., .1, .2)],
    })
    root = np.eye(4)
    root[:3, :3] = rotation @ Rotation.from_euler("x", 150, degrees=True).as_matrix()
    wire = np.array([0., 0., .020])
    root_tip = rotation @ [.0061, station, .0003] + origin
    root[:3, 3] = root_tip - root[:3, :3] @ wire
    wait = hbeam_p1_root.wait_above_opening(root, wire, sections, along, normal)

    expected_tip = rotation @ [.0056, station, .015] + origin
    np.testing.assert_allclose(wait[:3, :3], root[:3, :3], atol=1.e-12)
    np.testing.assert_allclose((wait @ np.r_[wire, 1.])[:3], expected_tip, atol=1.e-12)
    np.testing.assert_allclose((root @ np.r_[wire, 1.])[:3], root_tip, atol=1.e-12)
