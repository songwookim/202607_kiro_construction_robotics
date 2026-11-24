"""Scan previews show torch direction while hiding reference overlays and labels."""
import numpy as np
from builtin_interfaces.msg import Time
from visualization_msgs.msg import Marker
from construct_robot.nodes.scan_estimate_markers import build_markers


def test_scan_preview_has_torch_arrows_without_reference_overlays():
    start = np.array([0.1, 0.2, 0.3])
    goal = start + [0.0, 0.1, 0.0]
    result = build_markers(
        {"S": {"point": start}, "E": {"point": goal}},
        [{"k": 1, "start": start, "goal": goal,
          "aim_start": start + [0.002, 0., -0.04], "aim_goal": None,
          "start_z": np.array([0., 0., -1.]),
          "goal_z": np.array([0., 0., -1.])}], Time(),
        corrected_lines=[(1, start, goal)], reference_points=[("truth", start)],
    )
    assert result.markers[0].action == Marker.DELETEALL
    visible = result.markers[1:]
    assert all(m.type in (Marker.SPHERE, Marker.LINE_STRIP, Marker.ARROW) for m in visible)
    arrows = [m for m in visible if m.ns == "tcp_axes"]
    assert len(arrows) == 2
    assert np.isclose(arrows[0].points[1].x, start[0] + 0.002)
    assert np.isclose(arrows[0].points[1].z, start[2] - 0.04)
    assert np.isclose(arrows[1].points[1].z, goal[2] - 0.03)
    endpoints = [m for m in visible if m.ns == "tcp_endpoints"]
    assert len(endpoints) == 2
    assert endpoints[0].pose.position.x == start[0]
    assert endpoints[1].pose.position.y == goal[1]
    assert {m.ns for m in visible} == {
        "ends", "tcp_endpoints", "tcp_lines", "tcp_axes",
    }


def test_display_preparation_does_not_publish(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from construct_robot.nodes import scan_estimate_markers as module
    stamp = Time()
    node = SimpleNamespace(create_publisher=lambda *a: Mock(),
                           get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: stamp)))
    viz = module.EstimateViz(node)
    monkeypatch.setattr(module, "load_estimate", lambda scan: ({}, []))
    monkeypatch.setattr(module, "scan_cloud", lambda scan, stamp: "cloud")
    prepared = viz.prepare("scan")
    viz.cloud.publish.assert_not_called()
    viz.markers.publish.assert_not_called()
    assert viz.publish_prepared(prepared) == (0, 0)
    viz.cloud.publish.assert_called_once_with("cloud")


def test_gui_preview_prepares_in_worker_and_discards_superseded_result(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from construct_robot.gui import precision_sensing_test_panel as module
    workers, callbacks = [], []

    class DeferredThread:
        def __init__(self, target, daemon):
            self.target = target

        def start(self):
            workers.append(self.target)

    monkeypatch.setattr(module.threading, "Thread", DeferredThread)
    viz = SimpleNamespace(prepare=Mock(side_effect=lambda scan, *a, **kw: scan),
                          publish_prepared=Mock(return_value=(2, 4)))
    host = SimpleNamespace(log=Mock(), error=Mock(), post=lambda fn, *a: callbacks.append((fn, a)))
    panel = SimpleNamespace(host=host, viz=viz)
    module.PrecisionSensingTestPanel.show_estimate(panel, "old_scan")
    module.PrecisionSensingTestPanel.show_estimate(panel, "new_scan")
    viz.prepare.assert_not_called()              # caller/Tk is not doing cloud loading
    for worker in workers:
        worker()
    viz.publish_prepared.assert_not_called()     # publishing returns through the UI queue
    for callback, args in callbacks:
        callback(*args)
    viz.publish_prepared.assert_called_once_with("new_scan")


def test_3g_hides_estimate_pass_4_and_shows_loaded_targets(monkeypatch):
    """Operator 2026-11-13: 3G has three passes; the loaded P# START / GOAL (TCP + wire tip + waits) are drawn."""
    from types import SimpleNamespace
    from unittest.mock import Mock
    from construct_robot.nodes import scan_estimate_markers as module
    stamp = Time()
    node = SimpleNamespace(create_publisher=lambda *a: Mock(),
                           get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: stamp)))
    z = np.array([0., 0., -1.])
    rows = [{"k": k, "start": np.zeros(3), "goal": np.ones(3), "aim_start": None, "aim_goal": None,
             "start_z": z, "goal_z": z} for k in (1, 2, 3, 4)]
    monkeypatch.setattr(module, "load_estimate", lambda scan: ({}, rows))
    monkeypatch.setattr(module, "scan_cloud", lambda scan, stamp: "cloud")
    q = (0.0, 0.0, 0.0, 1.0)
    loaded = {"k": 2, "tip": [0.0, 0.0, 0.02],
              "targets": {"start": ((0.1, 0.0, 0.0), q), "goal": ((0.1, 0.2, 0.0), q),
                          "start_wait": ((0.1, 0.0, 0.1), q), "goal_wait": ((0.1, 0.2, 0.1), q)}}
    _cloud, markers, counts = module.EstimateViz(node).prepare("scan", max_pass=3, loaded=loaded)
    assert counts == (0, 3)
    assert not any(m.ns == "tcp_lines" and m.id == 4 for m in markers.markers)
    tips = [m for m in markers.markers if m.ns == "loaded_wire_tip"]
    assert len(tips) == 2 and np.isclose(tips[0].pose.position.z, 0.02) and np.isclose(tips[1].pose.position.y, 0.2)
    assert {m.ns for m in markers.markers} >= {"loaded_tcp", "loaded_wait", "loaded_tcp_line", "loaded_wire_tip_line"}
