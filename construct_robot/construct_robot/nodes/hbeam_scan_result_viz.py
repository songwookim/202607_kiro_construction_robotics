"""Display an archived H-beam capture in the welding GUI's RViz."""

from pathlib import Path
from time import monotonic

import numpy as np
from visualization_msgs.msg import Marker, MarkerArray

from construct_robot.application.hbeam_pass_arrival import NODES, WAIT_NODES, tcp
from construct_robot.application.hbeam_sensing import TOUCH_LABELS, read_report
from construct_robot.application.hbeam_scan_weld import P2_FROM_P1_SCHEMA, entry_motion, scan_entry
from construct_robot.core.scan_reference import aim_from_tcp
from construct_robot.nodes.scan_estimate_markers import EstimateViz, _marker, _pt, _section_layer

TAUGHT_COLOR = (1.0, 0.62, 0.12)
FIT_COLOR = (0.22, 1.0, 0.34)
WELD_TARGET_COLOR = (.15, .85, 1.)
CORRECTED_SECTION_COLOR = (.55, 1., .75)
OPENING_APPROACH_COLOR = (.95, .55, 1.)
DEVELOPMENT_COMPARISON_TOPIC = "/hongik_scanner/hbeam_development_pose_comparison"


def development_comparison_markers(passes, sections, wire, stamp):
    """Compare imported and current wire-tip paths on the development-only topic."""
    clear = Marker(action=Marker.DELETEALL)
    clear.header.frame_id, clear.header.stamp = "World", stamp
    markers = [clear]
    wire_h = np.r_[wire, 1.]
    for position, section in sections.items():
        start, goal = section[[0, -1]]
        boundary = [(a, b) for end in (start, goal) for a, b in zip(end[:-1], end[1:])]
        geometry = [point for edge in (*boundary, *zip(start, goal, strict=True)) for point in edge]
        markers.append(_section_layer(stamp, f"{position} fitted groove", geometry, (.62, .67, .72)))

    for position, number, taught, target, capture in passes:
        color = (1., .68, .2) if number == 1 else (.32, .65, 1.)
        for label, states in (("Apply", taught), ("Corrected", target)):
            if states is None:
                continue
            corrected = label == "Corrected"
            start, goal = np.asarray([(tcp(states[name]) @ wire_h)[:3] for name in NODES.values()])
            ns = f"{position} {label} P{number}"
            track = _marker(ns, 0, Marker.LINE_STRIP if corrected else Marker.LINE_LIST,
                            color, (.0025 if corrected else .0015, 0., 0.), stamp)
            if corrected:
                track.points = [_pt(start), _pt(goal)]
            else:
                track.points = [_pt(start + fraction * (goal - start)) for index in range(10)
                                for fraction in (index / 10., (index + .58) / 10.)]
            size = .0065 if corrected else .0045
            ends = _marker(ns, 1, Marker.SPHERE_LIST if corrected else Marker.CUBE_LIST,
                           color, (size,) * 3, stamp)
            ends.points = [_pt(start), _pt(goal)]
            markers.extend((track, ends))
            if corrected:
                text = _marker(ns, 2, Marker.TEXT_VIEW_FACING, color, (0., 0., .012), stamp)
                text.text = f"{position} P{number}  {capture}"
                text.pose.position = _pt(start + (0., .01, .018))
                markers.append(text)
    return MarkerArray(markers=markers)


SEQUENCE_TRACE_TOPIC = "/hongik_scanner/hbeam_sequence_trace"
TRACE_ESTIMATED_COLOR = (.62, .67, .72)
TRACE_REGISTERED_COLOR = (.55, 1., .75)
TRACE_TOUCH_COLOR = (.97, .28, .84)
TRACE_TAUGHT_COLOR = TAUGHT_COLOR
TRACE_PREDICTED_COLOR = WELD_TARGET_COLOR
TRACE_CONTACT_COLOR = (1., .2, .2)
TRACE_ACTUAL_COLOR = (1., .92, .2)


def _groove_segments(sections):
    """LINE_LIST points: each section's open contour and each landmark's line along the joint."""
    sections = np.asarray(sections, dtype=float)
    if sections.ndim != 3 or len(sections) < 2:
        return []
    contours = [point for section in sections[[0, -1]] for edge in zip(section[:-1], section[1:]) for point in edge]
    along = [point for column in sections.transpose(1, 0, 2) for edge in zip(column[:-1], column[1:])
             for point in edge]
    return contours + along


def sequence_trace_markers(trace, stamp):
    """RViz layers of hbeam_sequence_trace: per position / pass the estimated and registered groove, the corner
    touches, the taught / predicted weld START-GOAL and what the weld touched and travelled. One namespace per
    layer (toggle in the display's Namespaces)."""
    clear = Marker(action=Marker.DELETEALL)
    clear.header.frame_id, clear.header.stamp = "World", stamp
    markers = [clear]
    for position, passes in sorted((trace.get("positions") or {}).items()):
        up = np.array((0., 1., 0.) if position == "3G" else (0., 0., 1.))
        for number, entry in sorted(passes.items()):
            name = f"{position} P{number}"
            scan, weld = entry.get("scan") or {}, entry.get("weld") or {}
            predicted = {end: np.asarray(point, float) for end, point in (scan.get("predicted") or {}).items()}

            def points(namespace, color, rows, caption, size, lift, kind=Marker.SPHERE, distance_to=None):
                for index, end in enumerate(("start", "goal")):
                    if end not in rows:
                        continue
                    point = np.asarray(rows[end], float)
                    dot = _marker(namespace, index, kind, color, (size,) * 3, stamp)
                    dot.pose.position = _pt(point)
                    text = _marker(namespace, index + 2, Marker.TEXT_VIEW_FACING, color, (0., 0., .007), stamp)
                    text.text = f"{name} {end.upper()} {caption}"
                    if distance_to is not None and end in distance_to:
                        text.text += f" ({np.linalg.norm(point - distance_to[end]) * 1e3:.1f} mm)"
                    text.pose.position = _pt(point + lift * up)
                    markers.extend((dot, text))

            def line(namespace, mid, color, rows, width):
                track = _marker(namespace, mid, Marker.LINE_STRIP, color, (width, 0., 0.), stamp)
                track.points = [_pt(point) for point in rows]
                markers.append(track)

            for key, label, color in (("estimated_sections", "groove estimated", TRACE_ESTIMATED_COLOR),
                                      ("registered_sections", "groove registered", TRACE_REGISTERED_COLOR)):
                if key in scan:
                    markers.append(_section_layer(stamp, f"{name} {label}", _groove_segments(scan[key]), color))
            if touches := scan.get("touches"):
                points(f"{name} corner touch", TRACE_TOUCH_COLOR, touches, "CORNER TOUCH", .005, .030)
            if scan.get("taught"):
                points(f"{name} taught", TRACE_TAUGHT_COLOR, scan["taught"], "TAUGHT", .004, .016, Marker.CUBE)
            if predicted:
                points(f"{name} predicted", TRACE_PREDICTED_COLOR, predicted, "PREDICTED", .0055, .022)
                line(f"{name} predicted", 4, TRACE_PREDICTED_COLOR, [predicted[end] for end in NODES if end in predicted],
                     .0012)
            if "contact" in weld:
                points(f"{name} start contact", TRACE_CONTACT_COLOR, {"start": weld["contact"]}, "CONTACT", .005,
                       .038, distance_to=predicted)
            if registered := weld.get("registered"):
                points(f"{name} touch shifted", TRACE_ACTUAL_COLOR, registered, "TOUCH SHIFTED", .0045, .046,
                       Marker.CUBE, distance_to=predicted)
            if path := weld.get("path"):
                line(f"{name} actual path", 4, TRACE_ACTUAL_COLOR, path, .0018)
                points(f"{name} actual path", TRACE_ACTUAL_COLOR, {"start": path[0], "goal": path[-1]},
                       "ACTUAL", .006, .054, distance_to=predicted)
            if raw := scan.get("raw"):
                markers.extend(_raw_markers(name, raw, predicted if number == "1" else None, up, stamp))
            if plan := entry.get("plan"):
                markers.extend(_plan_markers(name, plan, PLAN_COLORS.get(name, (.8, .8, .8)), up, stamp))
    return MarkerArray(markers=markers)


RAW_COLORS = dict(lip=(1., .9, .2), root=(1., .55, .1), wall_corner=(1., .25, .25), floor_centre=(.85, .85, .85),
                  rule_1g_p1=(1., .2, 1.))
RAW_LABELS = dict(lip="LIP", root="ROOT", wall_corner="WALL CORNER", floor_centre="FLOOR MID", rule_1g_p1="RULE")


def section_offset(raw, a, b):
    """(in-section distance, across, up) mm from a to b: across (w, + toward the wall) and up (n) of the raw section;
    the part along the seam is left out (a landmark stands for its whole line along the joint)."""
    delta = (np.asarray(b, float) - np.asarray(a, float)) * 1000.
    across, up = float(delta @ raw["axes"]["w"]), float(delta @ raw["axes"]["n"])
    return float(np.hypot(across, up)), across, up


def _raw_markers(name, raw, predicted, up, stamp):
    """The raw laser section at each end (points), its landmarks and the P1 rule point; for P1 the predicted target's
    offset from the rule (across / up), so a wrong target shows as a red line."""
    out = []
    for index, (end, row) in enumerate(sorted(raw["ends"].items())):
        cloud = _marker(f"{name} raw section", index, Marker.POINTS, (.55, .85, 1.), (.0007, .0007, 0.), stamp)
        cloud.points = [_pt(point) for point in row["points"]]
        out.append(cloud)
        for j, (landmark, point) in enumerate(sorted(row["landmarks"].items())):
            color = RAW_COLORS.get(landmark, (.8, .8, .8))
            dot = _marker(f"{name} raw landmarks", index * 20 + j, Marker.SPHERE, color,
                          (.0022 if landmark != "rule_1g_p1" else .003,) * 3, stamp)
            dot.pose.position = _pt(point)
            out.append(dot)
            if landmark in ("root", "wall_corner", "rule_1g_p1", "lip"):
                text = _marker(f"{name} raw landmarks", index * 20 + j + 10, Marker.TEXT_VIEW_FACING, color,
                               (0., 0., .004), stamp)
                text.text = RAW_LABELS[landmark]
                text.pose.position = _pt(np.asarray(point) + (.006 + .004 * j) * up)
                out.append(text)
    for index, (end, seam_end) in enumerate(sorted((raw.get("end_of") or {}).items())):
        if not predicted or end not in predicted:
            continue
        rule = raw["ends"][seam_end]["landmarks"]["rule_1g_p1"]
        total, across, height = section_offset(raw, rule, predicted[end])
        color = (.2, 1., .3) if total <= 1. else (1., .2, .2)
        link = _marker(f"{name} target vs rule", index, Marker.LINE_STRIP, color, (.0008, 0., 0.), stamp)
        link.points = [_pt(rule), _pt(predicted[end])]
        text = _marker(f"{name} target vs rule", index + 2, Marker.TEXT_VIEW_FACING, color, (0., 0., .006), stamp)
        text.text = f"{name} {end.upper()} TARGET-RULE {total:.1f} mm (across {across:+.1f}, up {height:+.1f})"
        text.pose.position = _pt(np.asarray(predicted[end]) + .07 * up)
        out.extend((link, text))
    return out


LIVE_TOPIC = "/hongik_scanner/hbeam_live_tip"


def live_tip_markers(tip, trace, stamp, target_tolerance_mm=1.):
    """The live wire tip and its distances to the nearest raw section's landmarks (across / up mm) and to that
    pass's predicted target. Volatile topic, refreshed by the panel."""
    best = None
    for position, passes in (trace.get("positions") or {}).items():
        for number, entry in passes.items():
            scan = entry.get("scan") or {}
            raw = scan.get("raw")
            if not raw:
                continue
            for seam_end, row in raw["ends"].items():
                distance = np.linalg.norm(np.subtract(row["landmarks"]["root"], tip))
                if best is None or distance < best[0]:
                    target_end = next((end for end, name in (raw.get("end_of") or {}).items() if name == seam_end), None)
                    target = (scan.get("predicted") or {}).get(target_end) if number == "1" else None
                    best = (distance, f"{position} P{number}", raw, row, target)
    stamp_marker = lambda *args: _marker(*args, stamp)       # noqa: E731
    dot = stamp_marker("live wire tip", 0, Marker.SPHERE, (1., 1., 1.), (.003,) * 3)
    dot.pose.position = _pt(tip)
    markers = [dot]
    text = stamp_marker("live wire tip", 1, Marker.TEXT_VIEW_FACING, (1., 1., 1.), (0., 0., .006))
    text.pose.position = _pt(np.asarray(tip) + (0., 0., .03))
    if best is None or best[0] > .3:
        text.text = "WIRE TIP (no scanned groove nearby)"
        return MarkerArray(markers=[*markers, text])
    _, name, raw, row, target = best
    lines = []
    goal = target if target is not None else row["landmarks"]["rule_1g_p1"]
    total, across, height = section_offset(raw, goal, tip)
    dot.color.r, dot.color.g, dot.color.b = (.2, 1., .3) if total <= target_tolerance_mm else (1., .3, .2)
    lines.append(f"{name} TIP-{'TARGET' if target is not None else 'RULE'} {total:.1f} mm "
                 f"(across {across:+.1f}, up {height:+.1f})")
    for landmark in ("rule_1g_p1", "root", "wall_corner"):
        total, across, height = section_offset(raw, row["landmarks"][landmark], tip)
        lines.append(f"{RAW_LABELS[landmark]} {total:.1f} (across {across:+.1f}, up {height:+.1f})")
    text.text = "\n".join(lines)
    link = stamp_marker("live wire tip", 2, Marker.LINE_STRIP, (dot.color.r, dot.color.g, dot.color.b), (.0006, 0., 0.))
    link.points = [_pt(tip), _pt(goal)]
    return MarkerArray(markers=[*markers, text, link])


PLAN_COLORS = {"1G P1": (1., .55, .1), "1G P2": (.3, .6, 1.), "3G P1": (.3, 1., .4), "3G P2": (.85, .4, 1.)}


def _plan_markers(name, plan, color, up, stamp):
    """One pass's WAIT / START / GOAL / FINISH nodes, its straight motions and its joint moves (dashed)."""
    namespace = f"{name} plan"
    built = plan.get("source") == "rows"
    out = []
    segments = [point for line in plan.get("lines", ()) for edge in zip(line[:-1], line[1:]) for point in edge]
    motions = _marker(namespace, 0, Marker.LINE_LIST, color, (.0015, 0., 0.), stamp)
    motions.points = [_pt(point) for point in segments]
    dashes = []
    for a, b in plan.get("joint_links", ()):
        a, b = np.asarray(a, float), np.asarray(b, float)
        dashes.extend(a + (b - a) * fraction for index in range(12) for fraction in (index / 12., (index + .5) / 12.))
    links = _marker(namespace, 1, Marker.LINE_LIST, tuple(.55 + .45 * c for c in color), (.0008, 0., 0.), stamp)
    links.points = [_pt(point) for point in dashes]
    nodes = _marker(namespace, 2, Marker.SPHERE_LIST if built else Marker.CUBE_LIST, color, (.005,) * 3, stamp)
    nodes.points = [_pt(node["tip"]) for node in plan.get("nodes", ())]
    out.extend(marker for marker in (motions, links, nodes) if marker.points)
    seen = {}
    for index, node in enumerate(plan.get("nodes", ()), start=3):
        tip = np.asarray(node["tip"], float)
        count = seen.setdefault(node["label"], 0)
        seen[node["label"]] += 1
        text = _marker(namespace, index, Marker.TEXT_VIEW_FACING, color, (0., 0., .006), stamp)
        text.text = f"{name} {node['label']}" + ("" if built else " (states)")
        text.pose.position = _pt(tip + (.010 + .007 * count) * up)
        out.append(text)
    if plan.get("error"):
        anchor = next((node["tip"] for node in plan.get("nodes", ()) if node["label"] == "START"),
                      (plan.get("nodes") or [{"tip": (0., 0., 0.)}])[0]["tip"])
        text = _marker(namespace, 1000, Marker.TEXT_VIEW_FACING, TRACE_CONTACT_COLOR, (0., 0., .007), stamp)
        text.text = f"{name} NOT BUILT: {plan['source']}"
        text.pose.position = _pt(np.asarray(anchor, float) + .065 * up)
        out.append(text)
    if plan.get("obstacles"):
        out.append(_section_layer(stamp, f"{name} plan obstacles", plan["obstacles"], (1., .33, .47)))
    return out


def root_approach_markers(plan, wire, stamp):
    """Show the fixture-checked 1G approach and any blocking column geometry."""
    markers = []
    wire_h = np.r_[wire, 1.]
    for name, edges in plan.get("obstacles", {}).items():
        markers.append(_section_layer(stamp, f"1G P1 obstacle {name}", edges, (1., .54, .28)))
    for end, row in plan["routes"].items():
        namespace = f"1G P1 {end.upper()} fixture approach"
        goal = (np.asarray(row["nominal"]) @ wire_h)[:3]
        blocked = "blocked_at" in row
        color = (1., .33, .47) if blocked else (.75, 1., .27)
        if not blocked:
            poses = [*row["transit"], row["near"], row["nominal"]]
            track = _marker(namespace, 0, Marker.LINE_STRIP, color, (.0018, 0., 0.), stamp)
            track.points = [_pt((np.asarray(pose) @ wire_h)[:3]) for pose in poses]
            opening = _marker(namespace, 1, Marker.SPHERE, color, (.0048,) * 3, stamp)
            opening.pose.position = _pt((np.asarray(row["opening"]) @ wire_h)[:3])
            markers.extend((track, opening))
        label = _marker(namespace, 2, Marker.TEXT_VIEW_FACING, color, (0., 0., .01), stamp)
        label.text = f"{end.upper()} {'BLOCKED' if blocked else 'FIXTURE ROUTE'}"
        label.pose.position = _pt(goal + np.asarray(plan["normal_world"]) * .020)
        markers.append(label)
    return markers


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


def weld_contact_markers(stamp, position, number, touches, target=None, *, same_capture=False):
    """Show recorded contacts and the selected weld target together in World."""
    goals, waits = {}, {}
    section_lines, approach_lines = [], []
    if target is not None:
        wire = np.r_[target["wire_tcp_m"], 1.]
        goals = {label: (tcp(target["states"][state]) @ wire)[:3]
                 for label, state in zip(TOUCH_LABELS, NODES.values(), strict=True)}
        if root := target.get("root_approach"):
            sections = np.asarray(root["sections_world_m"], dtype=float)
            cross_sections = np.stack((sections[:, :-1], sections[:, 1:]), axis=2).reshape(-1, 3)
            edges = np.stack((sections[:-1], sections[1:]), axis=2).reshape(-1, 3)
            section_lines = np.concatenate((cross_sections, edges))
        if scan_entry(target):
            waits = {label: (tcp(target["states"][state]) @ wire)[:3]
                     for label, state in zip(TOUCH_LABELS, WAIT_NODES.values(), strict=True)}
            for end in NODES:
                points = [aim_from_tcp([getattr(pose.position, axis) for axis in "xyz"],
                                       [getattr(pose.orientation, axis) for axis in "xyzw"], wire[:3])
                          for pose in entry_motion(target, end)["points"]]
                approach_lines.extend(point for segment in zip(points[:-1], points[1:]) for point in segment)
    layers = (
        ("hbeam_weld_touches", TAUGHT_COLOR, "TOP TOUCH" if position == "1G" else "TOUCH", touches, .010),
        ("hbeam_weld_targets", WELD_TARGET_COLOR, "ROOT TARGET" if number == 1 else
         "FROM P1" if target and target.get("schema") == P2_FROM_P1_SCHEMA else
         "CAP TARGET" if target and target.get("cap_approach") else "WELD TARGET", goals, .018),
        ("hbeam_opening_wait", OPENING_APPROACH_COLOR, "OPENING WAIT", waits, .013),
    )
    markers = []
    for namespace, color, name, points, height in layers:
        for i, label in enumerate(TOUCH_LABELS):
            dot = _marker(namespace, i, Marker.SPHERE, color, (.0045,) * 3, stamp)
            caption = _marker(namespace, i + 2, Marker.TEXT_VIEW_FACING, color, (0., 0., .008), stamp)
            markers.extend((dot, caption))
            if label in points:
                point = np.asarray(points[label], float)
                dot.pose.position = _pt(point)
                side = "START" if i == 0 else "GOAL"
                caption.text = f"{position} P{number} {side} {name}"
                caption.pose.position = _pt(point + (0., .012 if i else -.012, height))
            else:
                dot.action = caption.action = Marker.DELETE
    guide = _marker("hbeam_weld_contact_to_target", 0, Marker.LINE_LIST, (.88, .88, .88), (.0008, 0., 0.), stamp)
    if same_capture:
        guide.points = [_pt(point) for label in TOUCH_LABELS if label in touches and label in goals
                        for point in (touches[label], goals[label])]
    if not guide.points:
        guide.action = Marker.DELETE
    section = _section_layer(stamp, "hbeam_touch_aligned_section", section_lines, CORRECTED_SECTION_COLOR)
    route = _section_layer(stamp, "hbeam_opening_approach", approach_lines, OPENING_APPROACH_COLOR)
    return MarkerArray(markers=[*markers, guide, section, route])


def _show_in_rviz(node_name, prepare):
    import rclpy
    from rclpy.duration import Duration

    rclpy.init(args=[])
    node = rclpy.create_node(node_name)
    try:
        viz = EstimateViz(node)
        prepared = prepare(node.get_clock().now().to_msg())
        deadline = monotonic() + 3
        while rclpy.ok() and monotonic() < deadline:
            if viz.cloud.get_subscription_count() and viz.markers.get_subscription_count():
                break
            rclpy.spin_once(node, timeout_sec=.10)
        if not (viz.cloud.get_subscription_count() and viz.markers.get_subscription_count()):
            raise ValueError("RViz scan cloud and estimate marker displays need to be enabled")
        summary = viz.publish_prepared(prepared)
        for publisher in (viz.cloud, viz.markers):
            if not publisher.wait_for_all_acked(Duration(seconds=2)):
                raise ValueError("RViz scan display did not acknowledge the result")
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return summary


def show_result(result_path):
    """Publish to the existing RViz displays without sending motion commands."""
    from hongik_scan_ros.viz import cloud_msg

    request, estimate = load_capture(result_path)
    points = reconstruct_cloud(request)

    def prepare(stamp):
        markers, ends = result_markers(request, estimate, stamp)
        return cloud_msg(points, request["base_frame"], stamp), markers, ends

    ends = _show_in_rviz("hongik_hbeam_scan_result", prepare)
    print(f"RVIZ RESULT READY: {len(points)} scan points, {ends} estimated ends", flush=True)
    return 0


def groove_overlay(scan, points_base, stamp, touches_world=None, *, landmark="bevel_root_m"):
    """Apply the same observed bevel-edge adjustment to the scan and its groove overlay."""
    from construct_robot.application.hbeam_p1_root import groove_sections
    from hongik_scan_ros.viz import cloud_msg

    sections, _, up = groove_sections(scan.measured)
    if candidate := scan.estimate.get("touch_candidate"):
        sections += candidate["translation_m"]
    world = scan.world_from_base
    sections_world = sections @ world[:3, :3].T + world[:3, 3]
    up_world = world[:3, :3] @ up
    center = sections_world[[0, -1], 1:3].mean(axis=1)
    cloud_world = points_base @ world[:3, :3].T + world[:3, 3]
    clear = Marker(action=Marker.DELETEALL)
    clear.header.frame_id, clear.header.stamp = "World", stamp
    markers = [clear]

    def line(namespace, points, color):
        track = _marker(namespace, 0, Marker.LINE_STRIP, color, (.002, 0., 0.), stamp)
        track.points = [_pt(point) for point in points]
        markers.append(track)

    def caption(namespace, label, point, color):
        text = _marker(namespace, 1, Marker.TEXT_VIEW_FACING, color, (0., 0., .010), stamp)
        text.text = label
        text.pose.position = _pt(point)
        markers.append(text)

    line("H-beam groove before touch", center, TAUGHT_COLOR)
    caption("H-beam groove before touch", "1G groove / scan", center[0] + .035 * up_world, TAUGHT_COLOR)
    metrics = None
    if touches_world is not None:
        from hongik_scan_ros.lab_hbeam_touch import rigid_from_two_points

        edge_columns = {"groove_top_m": (0, "bevel lip"), "bevel_root_m": (1, "bevel root")}
        if landmark not in edge_columns:
            raise ValueError(f"Unknown bevel landmark: {landmark}")
        column, edge_label = edge_columns[landmark]
        touches = np.asarray(touches_world, dtype=float)
        if touches.shape != (2, 3) or not np.isfinite(touches).all():
            raise ValueError("Bevel START and GOAL must be two finite World wire-tip points")
        bevel = sections_world[[0, -1], column]
        if (bevel[1] - bevel[0]) @ (touches[1] - touches[0]) < 0.:
            bevel = bevel[::-1]
        transform, metrics = rigid_from_two_points(bevel, touches)
        metrics.update(landmark=landmark, world_correction=transform.tolist())
        rotation, shift = transform[:3, :3], transform[:3, 3]
        cloud_world = cloud_world @ rotation.T + shift
        sections_world = sections_world @ rotation.T + shift
        center = center @ rotation.T + shift
        up_world = rotation @ up_world
        line("H-beam groove aligned by touch", center, WELD_TARGET_COLOR)
        caption("H-beam groove aligned by touch", "1G groove / aligned", center[1] + .035 * up_world, WELD_TARGET_COLOR)
        line("H-beam bevel edge aligned by touch", sections_world[[0, -1], column], CORRECTED_SECTION_COLOR)
        contact_color = (.97, .28, .84)
        for index, (label, point) in enumerate(zip(("START", "GOAL"), touches, strict=True)):
            dot = _marker("H-beam manual bevel corners", index, Marker.SPHERE, contact_color, (.006,) * 3, stamp)
            dot.pose.position = _pt(point)
            markers.append(dot)
            caption(f"H-beam manual bevel {label}", f"{label} / {edge_label}", point + .019 * up_world, contact_color)

    ends = sections_world[[0, -1]]
    contour = [point for end in ends for edge in zip(end[:-1], end[1:]) for point in edge]
    generators = [point for edge in zip(*ends, strict=True) for point in edge]
    markers.append(_section_layer(stamp, "H-beam groove cross section", contour + generators, (.65, .72, .78)))
    return cloud_msg(cloud_world, "World", stamp), MarkerArray(markers=markers), metrics


def show_groove_alignment(result_path, touches_world=None, *, landmark="bevel_root_m"):
    """Display 1G groove geometry in the shared scene using an archived return scan."""
    from construct_robot.application.hbeam_scan_weld import _scan
    from construct_robot.application.hbeam_sensing import HBeamFiles

    result_path = Path(result_path).resolve()
    files = HBeamFiles(result_path.parents[3], "top_flange")
    scan = _scan(files, result_path)
    if scan.request["stage"] != "pre_weld":
        raise ValueError("Bevel corner alignment requires a pre-weld 1G scan")
    points = reconstruct_cloud(scan.request)
    def prepare(stamp):
        return groove_overlay(scan, points, stamp, touches_world, landmark=landmark)

    metrics = _show_in_rviz("hongik_hbeam_groove_alignment", prepare)
    return dict(capture=scan.path.parent.name, points=len(points), alignment=metrics)


def show_shared_result(result_path):
    """A display failure leaves the scan and estimate results available for review."""
    import os

    if os.environ.get("HONGIK_HBEAM_SHARED_SCENE") != "1":
        return
    try:
        show_result(result_path)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        print(f"RVIZ RESULT UNAVAILABLE: {error}", flush=True)
