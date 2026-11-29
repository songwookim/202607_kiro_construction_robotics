"""Scan previews show torch direction while hiding reference overlays and labels."""
import numpy as np
from builtin_interfaces.msg import Time
from visualization_msgs.msg import Marker
from construct_robot.nodes.scan_estimate_markers import PLATE_TCP_FRAMES, build_markers, plate_pass_markers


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


def test_plate_preview_marks_the_final_endpoints_and_clears_only_its_own_markers():
    points = np.array([[.1, -.2, .3], [.1, -.2, .6]])
    stamp = Time(sec=5)
    markers = plate_pass_markers(stamp, "3G", 2, points, [0., 1., 0.], show_axes=True).markers
    assert [(m.header.frame_id, m.header.stamp, m.action) for m in markers[:5]] == [("World", stamp, Marker.ADD)] * 5
    spheres = [m.pose.position for m in markers if m.type == Marker.SPHERE]
    np.testing.assert_allclose([(point.x, point.y, point.z) for point in spheres], points)
    assert [m.text for m in markers if m.type == Marker.TEXT_VIEW_FACING] == ["3G P2 START", "3G P2 GOAL"]
    line = next(m for m in markers if m.type == Marker.LINE_STRIP)
    assert list(line.points) == spheres
    axes = [m for m in markers if m.type == Marker.ARROW]
    assert [m.header.frame_id for m in axes] == [frame for frame in PLATE_TCP_FRAMES for _ in range(3)]
    assert all(m.frame_locked and m.header.stamp == Time() for m in axes)
    assert axes[2].points[1].z > 0 and axes[2].color.b > axes[2].color.r
    clear = plate_pass_markers(stamp).markers
    assert {(m.ns, m.id) for m in clear} == {(m.ns, m.id) for m in markers}
    assert all(m.action == Marker.DELETE for m in clear)


def test_plate_preview_selection_discards_old_loads_and_reuses_the_scan_cloud(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from sensor_msgs.msg import PointCloud2

    from construct_robot.gui import plate_weld_panel as module

    workers, callbacks = [], []
    scan = tmp_path / "scan"
    scan.mkdir()
    (scan / "scan.npz").touch()
    node = SimpleNamespace(get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: Time())))
    viz = SimpleNamespace(show_plate=Mock(), clear_plate=Mock())
    cloud = Mock(return_value=PointCloud2())
    preview = SimpleNamespace(scan=scan, offsets=None, transform=None)
    geometry = Mock(return_value=SimpleNamespace(sections=np.zeros((4, 3))))
    host = SimpleNamespace(node=node, post=lambda fn, *args: callbacks.append((fn, args)), log=Mock(), error=Mock())
    panel = SimpleNamespace(host=host, _pass_viz=None, _pass_preview_key=None, _pass_preview_data=None,
                            _sensor=lambda _: {"calib_file": "calib.yaml"})

    class DeferredThread:
        def __init__(self, target, daemon):
            self.target = target

        def start(self):
            workers.append(self.target)

    monkeypatch.setattr(module.threading, "Thread", DeferredThread)
    monkeypatch.setattr(module, "PlatePassViz", lambda _: viz)
    monkeypatch.setattr(module, "scan_cloud", cloud)
    monkeypatch.setattr(module, "preview_geometry", geometry)
    points = Mock(return_value=np.empty((0, 3)))
    monkeypatch.setattr(module, "estimate_points", points)
    monkeypatch.setattr(module.plate_weld, "pass_preview", lambda *args, **kwargs: preview)
    show = module.PlateWeldPanel._update_pass_preview
    targets_only = (False, True, False, False)
    show(panel, ("1G", 1, "+X", "result.yaml", "one", targets_only), {})
    workers.pop()()
    callback, args = callbacks.pop()
    callback(*args)
    points.assert_not_called()
    cloud.assert_not_called()
    assert viz.show_plate.call_args.kwargs == dict(targets=True, sections=False, design=False)
    viz.show_plate.reset_mock()
    geometry.reset_mock()
    default = (True, True, False, False)
    all_layers = (True, True, True, True)

    show(panel, ("1G", 1, "+X", "result.yaml", "one", default), {})
    show(panel, ("1G", 2, "+X", "result.yaml", "two", default), {})
    cloud.assert_not_called()
    for work in workers:
        work()
    for callback, args in callbacks:
        callback(*args)
    cloud.assert_not_called()
    geometry.assert_called_once()
    points.assert_called_once_with(scan)
    viz.show_plate.assert_called_once_with("1G", 2, preview, geometry.return_value, None,
                                         targets=True, sections=True, design=False)

    for number in (2, 3):
        show(panel, ("1G", number, "+X", "result.yaml", f"pass-{number}", all_layers), {})
        workers[-1]()
        callback, args = callbacks[-1]
        callback(*args)
    cloud.assert_called_once()
    geometry.assert_called_once()
    assert viz.show_plate.call_args.args[:2] == ("1G", 3)

    viz.clear_plate.reset_mock()
    count = len(workers)
    show(panel, ("1G", 3, "+X", "result.yaml", "pass-3", (False,) * 4), {})
    viz.clear_plate.assert_called_once()
    assert len(workers) == count
    host.error.assert_not_called()


def test_sections_design_and_weld_frames_share_the_two_touch_registration(tmp_path):
    from construct_robot.application.plate_preview_geometry import preview_geometry
    from construct_robot.application.plate_weld import PlatePassPreview
    from construct_robot.core.scan_reference import SeamFrame, quat_matrix
    from construct_robot.nodes.scan_estimate_markers import PLATE_FRAME, PLATE_WIRE_FRAMES, plate_transforms

    square = np.array([[0., 0., 0.], [.2, 0., 0.]])
    frame = SeamFrame.from_estimate([1., 0., 0.], [0., 0., 1.])
    doc = {"frame": frame, "specimen": {"thickness_mm": 10., "root_gap_mm": 5.}, "root_gap_mm": 5.1,
           "ends": square + [0., .0051, 0.], "square_ends": square.tolist(), "weld_direction": "E->S",
           "bevel_sign_w": 1}
    offsets = {"start": [.018, .007, .015], "goal": [.019, .009, .0155]}
    local_wire = np.array([0., 0., .018])
    poses = (([.214, .009, .040], [0., 1., 0., 0.]), ([.021, .011, .041], [.6, 0., 0., .8]))
    preview = PlatePassPreview(tmp_path, poses, local_wire, doc, offsets)
    x, y = np.meshgrid(np.linspace(0., .2, 501), np.linspace(-.02, .025, 181))
    points = np.c_[x.ravel(), y.ravel(), np.full(x.size, .010)]
    points = np.vstack((points, points - [0., 0., .055]))  # fixture below the scan
    view = preview_geometry(preview, points)

    assert len(view.sections) > 300 and len(view.design) > 5
    start, goal = square[::-1] + list(offsets.values())
    np.testing.assert_allclose(view.origin, (start + goal) / 2)
    fraction = (view.sections[:, 0] - start[0]) / (goal[0] - start[0])
    np.testing.assert_allclose(view.sections[:, 2] - .010, start[2] + fraction * (goal[2] - start[2]))
    assert np.isclose(view.design[:, 2].min(), start[2])
    assert np.isclose(view.design[:, 2].max(), goal[2] + .010)

    transforms = plate_transforms(preview, view)
    assert [tf.child_frame_id for tf in transforms] == [
        PLATE_FRAME, PLATE_TCP_FRAMES[0], PLATE_WIRE_FRAMES[0], PLATE_TCP_FRAMES[1], PLATE_WIRE_FRAMES[1],
    ]
    for target, pose, tcp, wire in zip(preview.wire_points, poses, transforms[1::2], transforms[2::2], strict=True):
        pos = tcp.transform.translation
        q = tcp.transform.rotation
        relative = wire.transform.translation
        direction = view.axes @ quat_matrix([q.x, q.y, q.z, q.w])
        np.testing.assert_allclose(direction, quat_matrix(pose[1]), atol=1e-12)
        origin = view.origin + view.axes @ np.array([pos.x, pos.y, pos.z])
        np.testing.assert_allclose(origin + direction @ [relative.x, relative.y, relative.z], target, atol=1e-12)


def test_plate_display_defaults_hide_raw_and_design_and_clears_target_tf(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from construct_robot.nodes import scan_estimate_markers as module

    node = SimpleNamespace(create_publisher=lambda *args: Mock(), create_timer=Mock(),
                           get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: Time(sec=42))))
    broadcaster = Mock()
    monkeypatch.setattr(module, "TransformBroadcaster", lambda _: broadcaster)
    preview = SimpleNamespace(tcp_poses=((np.zeros(3), [0., 0., 0., 1.]), (np.ones(3), [0., 0., 0., 1.])),
                              wire_tcp_m=np.array([0., 0., .018]), wire_points=np.array([[0., 0., .018], [1., 1., 1.018]]))
    geometry = SimpleNamespace(origin=np.zeros(3), axes=np.eye(3), sections=np.ones((2, 3)), design=np.ones((2, 3)))
    viz = module.PlatePassViz(node)
    viz.show_plate("1G", 2, preview, geometry, None, targets=True, sections=True, design=False)
    assert len(broadcaster.sendTransform.call_args.args[0]) == 5
    assert all(tf.header.stamp == Time(sec=42) for tf in broadcaster.sendTransform.call_args.args[0])
    cloud = viz.cloud.publish.call_args.args[0]
    assert cloud.width == 0 and cloud.header.stamp == Time()
    assert all(marker.header.stamp == Time() for marker in viz.markers.publish.call_args.args[0].markers
               if marker.action == Marker.ADD)
    layers = {m.ns: m.action for m in viz.markers.publish.call_args.args[0].markers}
    assert layers["plate_processed_sections"] == Marker.ADD
    assert layers["plate_reference_shape"] == Marker.DELETE

    viz.show_plate("1G", 2, preview, geometry, None, targets=False, sections=False, design=True)
    assert [tf.child_frame_id for tf in broadcaster.sendTransform.call_args.args[0]] == [module.PLATE_FRAME]
    layers = {m.ns: m.action for m in viz.markers.publish.call_args.args[0].markers}
    assert layers["plate_pass_axes"] == Marker.DELETE and layers["plate_reference_shape"] == Marker.ADD
    viz.clear_plate()
    broadcaster.reset_mock()
    viz._broadcast()
    broadcaster.sendTransform.assert_not_called()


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


def test_a_held_scan_cloud_survives_the_pass_preview_refresh():
    """Operator 2026-11-29: after a failed plate scan the GUI refresh published an empty cloud over the scan."""
    from types import SimpleNamespace
    from construct_robot.gui.plate_weld_panel import PlateWeldPanel
    calls = []
    viz = SimpleNamespace(clear_plate=lambda keep_cloud=False: calls.append(keep_cloud))
    panel = SimpleNamespace(host=SimpleNamespace(node=object()), _pass_viz=viz, _pass_preview_key=("1G", 1),
                            _hold_scan_cloud=True)
    PlateWeldPanel._update_pass_preview(panel, None, {})
    PlateWeldPanel._update_pass_preview(panel, ("1G", 1, "-X", "r", "h", (True, True, True, False)), {})
    assert calls == [True] and panel._pass_preview_key == "scan_cloud"     # markers cleared once, cloud kept
