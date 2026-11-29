import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from builtin_interfaces.msg import Duration
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from construct_robot.nodes.hbeam_scan_preview import (
    PREVIEW_TOPIC, SCAN_APPROVAL, display_checked_scan, publish_checked_arrival, scan_preview_class,
)


def trajectory(names, positions, duration):
    return JointTrajectory(joint_names=names, points=[
        JointTrajectoryPoint(positions=positions[0]),
        JointTrajectoryPoint(positions=positions[1], time_from_start=duration),
    ])


def test_preview_keeps_joint_order_start_state_and_segment_timing():
    measured = JointState(name=["head", "joint2", "joint1"], position=[2.0, .01, .01])
    approach = trajectory(["joint1", "joint2"], [[0., 0.], [.2, .3]], Duration(nanosec=750000000))
    sweep = trajectory(["joint2", "joint1"], [[.3, .2], [.1, .4]], Duration(nanosec=800000000))
    display = display_checked_scan("hongik_v5", measured, [approach, sweep])
    assert display.model_id == "hongik_v5"
    assert list(display.trajectory_start.joint_state.position) == [2., 0., 0.]
    combined = display.trajectory[0].joint_trajectory
    assert combined.joint_names == ["joint1", "joint2"]
    assert [list(point.positions) for point in combined.points] == [[0., 0.], [.2, .3], [.4, .1]]
    assert [point.time_from_start for point in combined.points] == [
        Duration(), Duration(nanosec=750000000), Duration(sec=1, nanosec=550000000),
    ]
    assert list(sweep.points[1].positions) == [.1, .4]


def test_preview_rejects_discontinuous_checked_segments():
    settle = Duration(sec=1)
    approach = trajectory(["joint1"], [[0.], [.2]], settle)
    sweep = trajectory(["joint1"], [[.3], [.5]], settle)
    with pytest.raises(ValueError, match="changes joint branches"):
        display_checked_scan("hongik_v5", JointState(), [approach, sweep])


def test_arrival_publishes_the_checked_approach_and_descent_to_rviz():
    publisher = Mock()
    publisher.get_subscription_count.return_value = 1
    publisher.wait_for_all_acked.return_value = True
    node = Mock()
    node.create_publisher.return_value = publisher
    platform = SimpleNamespace(ctx=SimpleNamespace(node=node), robot_description='<robot name="v5"/>')
    approach = trajectory(["joint1"], [[0.], [.2]], Duration(sec=1))
    descent = trajectory(["joint1"], [[.2], [.24]], Duration(sec=1))

    publish_checked_arrival(platform, JointState(), [approach, descent])

    assert node.create_publisher.call_args.args[1] == PREVIEW_TOPIC
    preview = publisher.publish.call_args.args[0]
    assert preview.model_id == "v5"
    assert [list(point.positions) for point in preview.trajectory[0].joint_trajectory.points] == [[0.], [.2], [.24]]
    node.destroy_publisher.assert_called_once_with(publisher)


@pytest.fixture
def scan_backend(monkeypatch):
    class ScanStopped(Exception):
        def __init__(self, status, reason, *, category=None):
            super().__init__(reason)

    class Scan:
        def __init__(self):
            self.confirmations = []
            self.decline = False

        def _approach(self, plan, name):
            return name

        def _check_stop(self, _):
            pass

        def _confirm(self, name, *args):
            self.confirmations.append(name)
            if self.decline:
                raise ScanStopped("ABORTED", "operator declined")

    module = ModuleType("scan_l0.scan_back_forth")
    module.STATUS_REFUSED = "REFUSED"
    module.TURN_MOVE = "bf_turn"
    module.ScanBackForth = Scan
    module._Stop = ScanStopped
    module.leg_name = lambda leg, first: f"leg{leg}_{first}"
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return ScanStopped


def test_whole_scan_approval_checks_and_publishes_before_prompt(scan_backend, monkeypatch):
    published = []
    scan = scan_preview_class(publish_before_approval=published.append)()
    monkeypatch.setattr(scan, "_checked_preview", lambda plan, approach: "checked path")
    with pytest.raises(scan_backend, match="has not been approved"):
        scan._confirm("bf_descend", 0., 0., "local", "move")
    scan._approach({})
    assert published == ["checked path"]
    for move in ("bf_approach", "bf_descend", "leg1_S_to_E", "leg2_E_to_S", "bf_retreat"):
        scan._confirm(move, 0., 0., "scan", "move")
    assert scan.confirmations == [SCAN_APPROVAL]


def test_whole_scan_approval_refuses_failed_preview_and_honors_decline(scan_backend, monkeypatch):
    published = []
    scan = scan_preview_class(publish_before_approval=published.append)()

    def invalid_preview(*_):
        raise ValueError("blocked retreat")

    monkeypatch.setattr(scan, "_checked_preview", invalid_preview)
    with pytest.raises(scan_backend, match="blocked retreat"):
        scan._approach({})
    assert scan.confirmations == published == []

    monkeypatch.setattr(scan, "_checked_preview", lambda plan, approach: "checked path")
    scan._approach({})
    scan.decline = True
    with pytest.raises(scan_backend, match="operator declined"):
        scan._confirm("bf_approach", 0., 0., "joint", "move")
    with pytest.raises(scan_backend, match="has not been approved"):
        scan._confirm("bf_descend", 0., 0., "local", "move")


def test_individual_confirmation_stays_available(scan_backend):
    scan = scan_preview_class()()
    scan._confirm("bf_approach", 0., 0., "joint", "move")
    scan._confirm("bf_descend", 0., 0., "local", "move")
    assert scan.confirmations == ["bf_approach", "bf_descend"]


def test_optics_cache_reuses_candidates_but_rebinds_current_mount_and_misses_new_geometry(monkeypatch):
    import construct_robot.nodes.hbeam_scan_preview as preview

    monkeypatch.setattr(preview, "_VIEW_CACHE", preview.OrderedDict())
    monkeypatch.setattr(preview, "_view_inputs", lambda scan, mounts: (("geometry", scan.geometry),))
    scan = SimpleNamespace(geometry="old", _check_stop=Mock(), _p=Mock())
    mount = ("camera", [], object(), {})

    def search(mounts):
        return {"views": [{"specs": [(mounts[0], "S->E", 1, 20.0, 0.0)]}],
                "grid_step_deg": 6.0, "n_eval": 654}

    first = preview._optical_candidates(scan, [mount], search)
    first["views"][0]["specs"].clear()
    new_mount = ("camera", [], object(), {})
    cached = preview._optical_candidates(scan, [new_mount], Mock(side_effect=AssertionError))
    assert cached["n_eval"] == 0 and cached["cached_evaluations"] == 654
    assert cached["specs"][0][0] is new_mount
    scan.geometry = "moved"
    assert preview._optical_candidates(scan, [new_mount], search)["n_eval"] == 654
