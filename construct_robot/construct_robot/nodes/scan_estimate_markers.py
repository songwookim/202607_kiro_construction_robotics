"""RViz view of a direct / local scan and its Hongik estimate (display only, never commands).

MarkerArray /hongik_scanner/estimate_markers (World): seam ends S / E, per-pass START/GOAL points and connecting TCP / wire-tip lines
(3G: P1-P3 only). After P# load also the loaded pass's targets (ns loaded_*: START/GOAL TCP + wire tip, wait poses) -
the corrected values the robot executes before its touch.
Points, lines and TCP z-axis (torch direction) arrows are displayed without labels. PointCloud2
/hongik_scanner/scan_cloud: the scan's World points. Both latched (transient local).

    python3 -m construct_robot.nodes.scan_estimate_markers <scan_dir>     (publishes until Ctrl+C)
"""

import json
import math
import sys
import threading
from pathlib import Path

import numpy as np
import yaml
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Point, TransformStamped
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import PointCloud2, PointField
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from construct_robot.core.scan_reference import matrix_quat, quat_matrix
from construct_robot.io.scan_cloud import recorded_world_points

MARKER_TOPIC = "/hongik_scanner/estimate_markers"
CLOUD_TOPIC = "/hongik_scanner/scan_cloud"
FRAME = "World"
PASS_COLORS = ((1.0, 0.3, 0.2), (0.2, 0.9, 0.3), (0.3, 0.5, 1.0), (1.0, 0.8, 0.1), (0.9, 0.3, 0.9))
MAX_CLOUD_POINTS = 300_000
PLATE_FRAME = "plate_workpiece"
PLATE_TCP_FRAMES = ("plate_pass/start_tcp", "plate_pass/goal_tcp")
PLATE_WIRE_FRAMES = ("plate_pass/start_wire", "plate_pass/goal_wire")


def _find(doc, key):
    """First value of key anywhere in a nested YAML document."""
    if isinstance(doc, dict):
        if key in doc:
            return doc[key]
        for value in doc.values():
            found = _find(value, key)
            if found is not None:
                return found
    elif isinstance(doc, list):
        for value in doc:
            found = _find(value, key)
            if found is not None:
                return found
    return None


def _z_axis(q):
    x, y, z, w = (float(q[k]) for k in "xyzw")
    return np.array([2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)])


def load_estimate(scan_dir):
    """Ends and passes of <scan_dir>/hongik_estimate (estimate.json, kiro/pass_<k>[_info].yaml)."""
    out = Path(scan_dir).expanduser() / "hongik_estimate"
    ends = {}
    if (out / "estimate.json").is_file():
        for name, end in (json.loads((out / "estimate.json").read_text()).get("ends") or {}).items():
            if end:
                ends[name] = {"point": np.asarray(end["point_m"], float), "two_sided": bool(end.get("two_sided")),
                              "sigma_m": end.get("sigma_m")}
    passes = []
    for path in sorted((out / "kiro").glob("pass_[0-9]*.yaml")):
        if path.stem.endswith("_info"):
            continue
        doc = yaml.safe_load(path.read_text())
        info_path = path.with_name(f"{path.stem}_info.yaml")
        info = yaml.safe_load(info_path.read_text()) if info_path.is_file() else {}
        aim = _find(info, "aim_point_World_m") or {}
        row = {"k": int(doc["pass"])}
        for end in ("start", "goal"):
            pose = doc[f"current_{end}"]
            row[end] = np.array([pose["position_m"][a] for a in "xyz"], float)
            row[f"{end}_z"] = _z_axis(pose["orientation_xyzw"])
            row[f"aim_{end}"] = np.asarray(aim[end], float) if end in aim else None
        passes.append(row)
    return ends, passes


def _marker(ns, mid, kind, color, scale, stamp):
    m = Marker()
    m.header.frame_id, m.header.stamp = FRAME, stamp
    m.ns, m.id, m.type, m.action = ns, mid, kind, Marker.ADD
    m.pose.orientation.w = 1.0
    m.scale.x, m.scale.y, m.scale.z = scale
    m.color.r, m.color.g, m.color.b, m.color.a = (*color, 1.0)
    return m


def _pt(v):
    return Point(x=float(v[0]), y=float(v[1]), z=float(v[2]))


def plate_pass_markers(stamp, position=None, number=None, points=None, normal=None, *, show_axes=False):
    """Show the selected pass's wire-tip points and attach the XYZ arrows to its TCP TF."""
    namespace = "plate_pass_targets"
    axis_namespace = "plate_pass_axes"
    axis_markers = [Marker(ns=axis_namespace, id=i, action=Marker.DELETE) for i in range(6)]
    if points is None:
        markers = [Marker(ns=namespace, id=i, action=Marker.DELETE) for i in range(5)]
        for marker in markers + axis_markers:
            marker.header.frame_id, marker.header.stamp = FRAME, stamp
        return MarkerArray(markers=markers + axis_markers)

    points = np.asarray(points, float)
    if points.shape != (2, 3) or not np.isfinite(points).all():
        raise ValueError("invalid flat-plate pass targets")
    line = _marker(namespace, 4, Marker.LINE_STRIP, (0.2, 0.9, 1.0), (.0012, 0., 0.), stamp)
    line.points = [_pt(point) for point in points]
    markers = [line]
    for i, (label, color) in enumerate((("START", (.15, 1., .3)), ("GOAL", (1., .52, .15)))):
        dot = _marker(namespace, i, Marker.SPHERE, color, (.005,) * 3, stamp)
        dot.pose.position = _pt(points[i])
        text = _marker(namespace, i + 2, Marker.TEXT_VIEW_FACING, color, (0., 0., .014), stamp)
        text.text = f"{position} P{number} {label}"
        text.pose.position = _pt(points[i] + .024 * np.asarray(normal))
        markers.extend((dot, text))
        if show_axes:
            for j, color in enumerate(((1., .12, .12), (.16, 1., .18), (.21, .53, 1.))):
                axis = _marker(axis_namespace, i * 3 + j, Marker.ARROW, color, (.0013, .003, .004), Time())
                axis.header.frame_id, axis.frame_locked = PLATE_TCP_FRAMES[i], True
                axis.points = [Point(), _pt(np.eye(3)[j] * (.027 if j == 2 else .018))]
                axis_markers[i * 3 + j] = axis
    return MarkerArray(markers=markers + axis_markers)


def _section_layer(stamp, namespace, segments, color):
    marker = _marker(namespace, 0, Marker.LINE_LIST, color, (.0008, 0., 0.), stamp)
    if len(segments):
        marker.points = [_pt(point) for point in segments]
    else:
        marker.action = Marker.DELETE
    return marker


def plate_transforms(preview, geometry, *, targets=True):
    """World -> workpiece -> exact final TCP poses -> wire tips."""
    def transform(parent, child, xyz, quat):
        tf = TransformStamped()
        tf.header.frame_id, tf.child_frame_id = parent, child
        t, q = tf.transform.translation, tf.transform.rotation
        t.x, t.y, t.z = map(float, xyz)
        q.x, q.y, q.z, q.w = map(float, quat)
        return tf

    axes, origin = geometry.axes, geometry.origin
    frames = [transform(FRAME, PLATE_FRAME, origin, matrix_quat(axes))]
    if targets:
        for (xyz, quat), tcp, wire in zip(preview.tcp_poses, PLATE_TCP_FRAMES, PLATE_WIRE_FRAMES, strict=True):
            frames.append(transform(PLATE_FRAME, tcp, (xyz - origin) @ axes, matrix_quat(axes.T @ quat_matrix(quat))))
            frames.append(transform(tcp, wire, preview.wire_tcp_m, (0., 0., 0., 1.)))
    return frames


def _loaded_markers(loaded, stamp):
    """Operator 2026-11-13: the loaded P#'s targets (after the adjustment file) - white spheres START / GOAL TCP, its
    pass colour for the expected real wire tip (model tip + tip_offset_world, i.e. - the common tcp_shift) + line, small cubes for the wait poses joined to their end."""
    from construct_robot.core.scan_reference import aim_from_tcp
    k = int(loaded["k"])
    color = PASS_COLORS[(k - 1) % len(PASS_COLORS)]
    targets, tip = loaded["targets"], loaded.get("tip")
    out = []
    aims = {}
    for j, end in enumerate(("start", "goal")):
        pos, quat = targets[end]
        sphere = _marker("loaded_tcp", j, Marker.SPHERE, (1.0, 1.0, 1.0), (0.006, 0.006, 0.006), stamp)
        sphere.pose.position = _pt(pos)
        out.append(sphere)
        if tip is not None:
            aims[end] = aim_from_tcp(pos, quat, tip) + np.asarray(loaded.get("tip_offset_world") or (0.0,) * 3, float)
            aim = _marker("loaded_wire_tip", j, Marker.SPHERE, color, (0.005, 0.005, 0.005), stamp)
            aim.pose.position = _pt(aims[end])
            out.append(aim)
            arrow = _marker("loaded_torch", j, Marker.ARROW, (1.0, 1.0, 1.0), (0.001, 0.002, 0.003), stamp)
            arrow.points = [_pt(pos), _pt(aims[end])]
            out.append(arrow)
        wait = targets.get(f"{end}_wait")
        if wait is not None:
            cube = _marker("loaded_wait", j, Marker.CUBE, (0.8, 0.8, 0.8), (0.006, 0.006, 0.006), stamp)
            cube.pose.position = _pt(wait[0])
            link = _marker("loaded_wait_link", j, Marker.LINE_STRIP, (0.8, 0.8, 0.8), (0.0008, 0.0, 0.0), stamp)
            link.points = [_pt(wait[0]), _pt(pos)]
            out += [cube, link]
    line = _marker("loaded_tcp_line", 0, Marker.LINE_STRIP, (1.0, 1.0, 1.0), (0.0015, 0.0, 0.0), stamp)
    line.points = [_pt(targets["start"][0]), _pt(targets["goal"][0])]
    out.append(line)
    if len(aims) == 2:
        seam = _marker("loaded_wire_tip_line", 0, Marker.LINE_STRIP, color, (0.002, 0.0, 0.0), stamp)
        seam.points = [_pt(aims["start"]), _pt(aims["goal"])]
        out.append(seam)
    return out


def build_markers(ends, passes, stamp, corrected_lines=(), reference_points=(), loaded=None):
    """Display estimated geometry only; correction/reference inputs remain API-compatible but hidden. `loaded`
    ({"k", "targets": {end: (xyz, quat_xyzw)}, "tip"}) adds the loaded pass's targets."""
    markers = MarkerArray()
    clear = Marker()
    clear.action = Marker.DELETEALL
    markers.markers.append(clear)
    for i, (name, end) in enumerate(sorted(ends.items())):
        color = (0.1, 0.9, 0.1) if name == "S" else (0.95, 0.1, 0.1)
        sphere = _marker("ends", i, Marker.SPHERE, color, (0.006, 0.006, 0.006), stamp)
        sphere.pose.position = _pt(end["point"])
        markers.markers.append(sphere)
    for row in passes:
        k, color = row["k"], PASS_COLORS[(row["k"] - 1) % len(PASS_COLORS)]
        line = _marker("tcp_lines", k, Marker.LINE_STRIP, color, (0.0015, 0.0, 0.0), stamp)
        line.points = [_pt(row["start"]), _pt(row["goal"])]
        markers.markers.append(line)
        if row["aim_start"] is not None and row["aim_goal"] is not None:
            aim = _marker("wire_tip_lines", k, Marker.LINE_STRIP, tuple(0.5 + 0.5 * c for c in color), (0.0008, 0.0, 0.0), stamp)
            aim.points = [_pt(row["aim_start"]), _pt(row["aim_goal"])]
            markers.markers.append(aim)
        for j, end in enumerate(("start", "goal")):
            point = _marker("tcp_endpoints", 10 * k + j, Marker.SPHERE, color,
                            (0.004, 0.004, 0.004), stamp)
            point.pose.position = _pt(row[end])
            markers.markers.append(point)
            arrow = _marker("tcp_axes", 10 * k + j, Marker.ARROW, color,
                            (0.00075, 0.0015, 0.002), stamp)
            tip = row.get(f"aim_{end}")
            if tip is None:
                tip = row[end] + 0.03 * row[f"{end}_z"]
            arrow.points = [_pt(row[end]), _pt(tip)]
            markers.markers.append(arrow)
    if loaded is not None:
        markers.markers.extend(_loaded_markers(loaded, stamp))
    return markers


def scan_cloud(scan_dir, stamp):
    """The scan's World points; re-based like its estimate when that used another calib (calib_used.json)."""
    scan_dir = Path(scan_dir).expanduser()
    with np.load(scan_dir / "scan.npz") as data:
        index = data["points_frame_index"] if "points_frame_index" in data.files else None
        T_old = data["T_world_optical"] if "T_world_optical" in data.files else None
        points = np.asarray(recorded_world_points(data, index=index, poses=T_old), np.float32).reshape(-1, 3)
    step = int(math.ceil(len(points) / MAX_CLOUD_POINTS)) if len(points) > MAX_CLOUD_POINTS else 1
    points = points[::step]
    used_path = scan_dir / "hongik_estimate" / "calib_used.json"
    if index is not None and used_path.is_file():
        used = json.loads(used_path.read_text())
        if used.get("rebased") and used.get("recorded") and used.get("used"):
            from construct_robot.core.scan_calib import calib_matrix, rebase_optical, rebase_points
            T_new = rebase_optical(T_old, calib_matrix(used["recorded"]["xyz"], used["recorded"]["rpy"]),
                                   calib_matrix(used["used"]["xyz"], used["used"]["rpy"]))
            points = rebase_points(points, index[::step], T_old, T_new).astype(np.float32)
    return _cloud_message(points, stamp)


def _cloud_message(points, stamp):
    msg = PointCloud2()
    msg.header.frame_id, msg.header.stamp = FRAME, stamp
    msg.height, msg.width = 1, len(points)
    msg.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate("xyz")]
    msg.is_bigendian, msg.point_step, msg.row_step, msg.is_dense = False, 12, 12 * len(points), True
    msg.data = points.tobytes()
    return msg


class EstimateViz:
    def __init__(self, node):
        self.node = node
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.markers = node.create_publisher(MarkerArray, MARKER_TOPIC, qos)
        self.cloud = node.create_publisher(PointCloud2, CLOUD_TOPIC, qos)

    def prepare(self, scan_dir, corrected_lines=(), reference_points=(), max_pass=None, loaded=None):
        """Load/transform display data in a worker without publishing it yet. `max_pass` hides later estimate passes
        (3G: 3 - the estimator also writes a pass 4)."""
        stamp = self.node.get_clock().now().to_msg()
        ends, passes = load_estimate(scan_dir)
        if max_pass is not None:
            passes = [row for row in passes if row["k"] <= int(max_pass)]
        return (scan_cloud(scan_dir, stamp),
                build_markers(ends, passes, stamp, corrected_lines, reference_points, loaded),
                (len(ends), len(passes)))

    def publish_prepared(self, prepared):
        cloud, markers, counts = prepared
        self.cloud.publish(cloud)
        self.markers.publish(markers)
        return counts

    def show(self, scan_dir, corrected_lines=(), reference_points=()):
        """Publish the scan cloud and the estimate markers; returns (n ends, n passes)."""
        return self.publish_prepared(self.prepare(scan_dir, corrected_lines, reference_points))


class PlatePassViz(EstimateViz):
    """Publish the selected flat-plate layers and refresh their display-only TF."""

    def __init__(self, node):
        super().__init__(node)
        self._lock = threading.Lock()
        self._frames = []
        self.tf = TransformBroadcaster(node)
        self.timer = node.create_timer(.1, self._broadcast)

    def _broadcast(self):
        stamp = self.node.get_clock().now().to_msg()
        with self._lock:
            for frame in self._frames:
                frame.header.stamp = stamp
            if self._frames:
                self.tf.sendTransform(self._frames)

    def show_plate(self, position, number, preview, geometry, cloud, *, targets, sections, design):
        # The archived scene is fixed. A newly opened RViz window must use the latest display TF.
        stamp = Time()
        with self._lock:
            self._frames = plate_transforms(preview, geometry, targets=targets)
        self._broadcast()
        normal = geometry.axes[:, 2]
        markers = (plate_pass_markers(stamp, position, number, preview.wire_points, normal, show_axes=True)
                   if targets else plate_pass_markers(stamp))
        markers.markers.extend((
            _section_layer(stamp, "plate_processed_sections", geometry.sections if sections else (), (.18, .85, 1.)),
            _section_layer(stamp, "plate_reference_shape", geometry.design if design else (), (1., .7, .3)),
        ))
        self.markers.publish(markers)
        if cloud is None:
            cloud = _cloud_message(np.empty((0, 3), np.float32), stamp)
        else:
            cloud.header.stamp = stamp
        self.cloud.publish(cloud)

    def clear_plate(self, keep_cloud=False):
        """keep_cloud: leave the last scan cloud (published by the recorder) on screen."""
        with self._lock:
            self._frames = []
        stamp = self.node.get_clock().now().to_msg()
        markers = plate_pass_markers(stamp)
        markers.markers.extend((
            _section_layer(stamp, "plate_processed_sections", (), (0., 0., 0.)),
            _section_layer(stamp, "plate_reference_shape", (), (0., 0., 0.)),
        ))
        self.markers.publish(markers)
        if not keep_cloud:
            self.cloud.publish(_cloud_message(np.empty((0, 3), np.float32), stamp))


def main(argv=None):
    import rclpy
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__)
        return 2
    rclpy.init()
    node = rclpy.create_node("scan_estimate_markers")
    ends, passes = EstimateViz(node).show(argv[0])
    print(f"published {ends} end(s), {passes} pass(es) on {MARKER_TOPIC} and the scan on {CLOUD_TOPIC} (Ctrl+C to stop)")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
