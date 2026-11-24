"""Display an archived H-beam capture in the welding GUI's RViz."""

from pathlib import Path
from time import monotonic

import numpy as np

from construct_robot.application.hbeam_sensing import read_report
from construct_robot.nodes.scan_estimate_markers import EstimateViz, _marker, _pt

TAUGHT_COLOR = (1.0, 0.62, 0.12)
FIT_COLOR = (0.22, 1.0, 0.34)


def load_capture(result_path):
    result_path = Path(result_path)
    result = read_report(result_path)
    capture = result.get("capture") or {}
    if result.get("dry_run") or capture.get("status") != "OK":
        raise ValueError("RViz needs a completed H-beam capture")
    ends = result_path.parent / "ends"
    request = read_report(ends / "request.json")
    if not request:
        raise ValueError(f"No scan request found in {ends}")
    estimate = read_report(ends / "end_estimate.json")
    if estimate.get("frame") != request["base_frame"]:
        estimate = {}
    return request, estimate


def reconstruct_cloud(request):
    from scan_l0.kiro_ends import _load_leg
    from scan_l0.kiro_joint_delivery import raw_sources

    points = []
    mount = request.get("sensor_mount") or {}
    override = np.asarray(mount["T_flange_opt_m"], float) if mount.get("use") == "override" else None
    for raw, _leg in raw_sources(request):
        res = _load_leg(raw, override)["res"]
        T = res.T_base_opt[::4]
        x, z = (np.asarray(v)[::4, ::4] * .001 for v in (res.x_mm, res.z_mm))
        xyz = T[:, None, :3, 3] + x[..., None] * T[:, None, :3, 0] + z[..., None] * T[:, None, :3, 2]
        keep = res.valid[::4, ::4] & np.isfinite(xyz).all(axis=2)
        for flags in (getattr(res, "unsynced", None), getattr(res, "ts_flag", None)):
            if flags is not None:
                keep &= ~np.asarray(flags, dtype=bool)[::4, None]
        points.append(xyz[keep])
    if not points or not all(len(leg) for leg in points):
        raise ValueError("The H-beam capture has no valid profile points in one or more legs")
    return np.concatenate(points)


def result_markers(request, estimate, stamp):
    from visualization_msgs.msg import Marker, MarkerArray

    frame = request["base_frame"]
    markers = MarkerArray(markers=[Marker(action=Marker.DELETEALL)])
    markers.markers[0].header.frame_id = frame

    def add(namespace, index, kind, color, scale):
        marker = _marker(namespace, index, kind, color, scale, stamp)
        marker.header.frame_id = frame
        markers.markers.append(marker)
        return marker

    taught = np.array([request["S0_m"], request["E0_m"]], dtype=float)
    add("hbeam_teach", 0, Marker.LINE_STRIP, TAUGHT_COLOR, (.002, 0.0, 0.0)).points = [_pt(p) for p in taught]
    task = estimate.get("task_ends") or {}
    if not (estimate.get("endpoints_ready") or estimate.get("touch_ready")) or not all(k in task for k in ("S", "E")):
        return markers, 0
    points = np.array([task[k]["point_base_mm"] for k in ("S", "E")], dtype=float) * .001
    if points.shape != (2, 3) or not np.isfinite(points).all():
        raise ValueError("Invalid H-beam end coordinates")
    normal = np.asarray((estimate.get("seam_frame") or {}).get("n", request["plate_normal"]), dtype=float)
    direction = points[1] - points[0]
    length = np.linalg.norm(direction)
    if length <= 0:
        raise ValueError("The two H-beam ends coincide")
    direction /= length
    add("hbeam_fit", 0, Marker.LINE_STRIP, FIT_COLOR, (.003, 0.0, 0.0)).points = [_pt(p) for p in points]
    add("hbeam_end_offset", 0, Marker.LINE_LIST, (.92, .92, .92), (.001, 0.0, 0.0)).points = [
        _pt(p) for pair in zip(taught, points) for p in pair
    ]
    inferred = (estimate.get("touch_candidate") or {}).get("inferred_end")
    for i, (end, point) in enumerate(zip(("S", "E"), points)):
        color = TAUGHT_COLOR if inferred == end else FIT_COLOR
        add("hbeam_fit", i + 1, Marker.SPHERE, color, (.007,) * 3).pose.position = _pt(point)
        label = add("hbeam_fit", i + 3, Marker.TEXT_VIEW_FACING, color, (0., 0., .016))
        label.text = f"{end} (design)" if inferred == end else end
        label.pose.position = _pt(point + .023 * normal + (.016 if i else -.016) * direction)
    return markers, len(points)


def show_result(result_path):
    """Publish to the existing RViz displays without sending motion commands."""
    import rclpy
    from rclpy.duration import Duration
    from hongik_scan_ros.viz import cloud_msg

    request, estimate = load_capture(result_path)
    points = reconstruct_cloud(request)
    rclpy.init(args=[])
    node = rclpy.create_node("hongik_hbeam_scan_result")
    try:
        viz = EstimateViz(node)
        stamp = node.get_clock().now().to_msg()
        markers, ends = result_markers(request, estimate, stamp)
        cloud = cloud_msg(points, request["base_frame"], stamp)
        deadline = monotonic() + 3
        while rclpy.ok() and monotonic() < deadline:
            if viz.cloud.get_subscription_count() and viz.markers.get_subscription_count():
                break
            rclpy.spin_once(node, timeout_sec=.10)
        if not (viz.cloud.get_subscription_count() and viz.markers.get_subscription_count()):
            raise ValueError("RViz scan cloud and estimate marker displays need to be enabled")
        viz.publish_prepared((cloud, markers, (ends, 0)))
        for publisher in (viz.cloud, viz.markers):
            if not publisher.wait_for_all_acked(Duration(seconds=2)):
                raise ValueError("RViz scan display did not acknowledge the result")
        print(f"RVIZ RESULT READY: {len(points)} scan points, {ends} estimated ends", flush=True)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


def show_shared_result(result_path):
    """A display failure leaves the scan and estimate results available for review."""
    import os

    if os.environ.get("HONGIK_HBEAM_SHARED_SCENE") != "1":
        return
    try:
        show_result(result_path)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        print(f"RVIZ RESULT UNAVAILABLE: {error}", flush=True)
