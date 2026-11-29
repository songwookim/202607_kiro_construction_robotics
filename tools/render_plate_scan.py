#!/usr/bin/env python3
"""Render the active flat-plate scan in the same frame as its final pass targets."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from construct_robot.application import plate_weld
from construct_robot.application.kiro_estimate import estimate_points
from construct_robot.application.plate_reconstruction import reconstruct_plate
from construct_robot.io.teaching_yaml import teaching_config_dir


MODEL_COLORS = ((.57, .64, .73), (.66, .73, .81), (.38, .43, .51))
TIP_COLORS = ("#167549", "#c6521a")
MODEL_FRAME = "plate_scan_reconstruction"
MARKER_TOPIC = "/hongik_scanner/plate_reconstruction"


def active_scan(position, number):
    state = plate_weld.read_yaml(plate_weld.work_dir(position) / "state.yaml")
    result = plate_weld.read_yaml(Path(state["result"]))
    number = min(result["passes"]) if number is None else number
    calibration = plate_weld.read_yaml(Path(state["reference"]))["calibration"]["path"]
    preview = plate_weld.pass_preview(result, calibration, position, number, bevel_direction=state["bevel_direction_world"])
    estimate = json.loads((preview.scan / "hongik_estimate/estimate.json").read_text())
    job = Path(estimate["specimen_job"])
    design = plate_weld.read_yaml(job)["specimen"]
    if "plate_widths_mm" not in design:
        design["plate_widths_mm"] = [float(design["plate_width_mm"]) / 2] * 2
    backing = plate_weld.read_yaml(teaching_config_dir() / "plate_scan_views.yaml")["specimen"]["backing_width_mm"]
    model = reconstruct_plate(preview, estimate_points(preview.scan), estimate, design, backing_width_mm=backing)
    if not len(model.measured_groove.faces):
        raise ValueError(f"No usable measured groove surface in {preview.scan}")
    return number, preview, estimate, design, backing, model


def export_mesh(path, model, preview, position, number):
    import trimesh

    scene = trimesh.Scene(metadata={"source": preview.scan.name, "units": "m", "position": position, "pass": number})
    pieces = (*model.solids, model.measured_groove, model.measured_plates)
    for piece, color in zip(pieces, (*MODEL_COLORS[:len(model.solids)], (.09, .68, .83), (.25, .48, .58)), strict=True):
        if len(piece.faces):
            # Map the workpiece's Z (normal) to glTF's up axis. Preserve handedness and metre scale.
            xyz = piece.vertices[:, (0, 2, 1)] * [1., 1., -1.]
            mesh = trimesh.Trimesh(vertices=xyz, faces=piece.faces, process=False)
            mesh.visual.face_colors = np.array([*color, 1.]) * 255
            scene.add_geometry(mesh, geom_name=piece.name, node_name=piece.name)
    path.write_bytes(scene.export(file_type="glb"))


def draw_snapshot(path, position, number, preview, estimate, design, backing, model):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "axes.unicode_minus": False,
                         "font.size": 10, "axes.labelcolor": "#405466", "text.color": "#16293b"})
    r = model.registration
    tips = (preview.wire_points - r.origin) @ r.axes * 1000
    groove = model.measured_groove
    g_xyz = groove.vertices * 1000
    event = datetime.strptime(preview.scan.name, "%Y%m%d-%H%M%S_scan")
    figure = plt.figure(figsize=(15.2, 9.0), facecolor="#f3f6f9")
    figure.text(.055, .956, f"{position} 평판 시편 3D 재구성", fontsize=26, weight="bold")
    figure.text(.056, .912, f"보정 스캔 {event:%Y.%m.%d  %H:%M:%S}  ·  시편 좌표계  ·  P{number} 와이어 목표점",
                fontsize=12, color="#476178")
    layout = figure.add_gridspec(2, 6, left=.06, right=.954, bottom=.142, top=.859, hspace=.46, wspace=.53,
                                height_ratios=[1.35, 1.])

    scene = figure.add_subplot(layout[0, :3], projection="3d", facecolor="#e7edf4", computed_zorder=False)
    elevation, azimuth = 34, -145
    el, az = np.deg2rad([elevation, azimuth])
    toward_camera = [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]
    scene_faces, scene_colors = [], []
    for body, color in zip(model.solids, MODEL_COLORS, strict=False):
        faces = body.vertices[body.faces] * 1000
        normal = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
        facing = normal @ toward_camera > 0
        faces, normal = faces[facing], normal[facing]
        light = np.maximum(0., (normal @ [0.25, -.38, .89]) / np.linalg.norm(normal, axis=1))
        scene_faces.append(faces)
        scene_colors.append(np.asarray(color)[None, :] * (.76 + .24 * light[:, None]))
    scene_faces.append(g_xyz[groove.faces])
    scene_colors.append(np.broadcast_to((.05, .61, .73), (len(groove.faces), 3)))
    scene.add_collection3d(Poly3DCollection(np.concatenate(scene_faces), facecolors=np.concatenate(scene_colors),
                                           linewidths=0., zorder=1))
    scene.scatter(*tips.T, s=38, c=TIP_COLORS, ec="white", depthshade=False, zorder=3)
    mins = np.vstack([solid.vertices for solid in model.solids]).min(axis=0) * 1000
    maxs = np.vstack([solid.vertices for solid in model.solids]).max(axis=0) * 1000
    scene.set(xlim=(mins[0] - 8, maxs[0] + 8), ylim=(mins[1] - 8, maxs[1] + 8), zlim=(mins[2] - 8, maxs[2] + 8))
    scene.set_box_aspect((maxs[0] - mins[0], maxs[1] - mins[1], 40), zoom=.98)
    scene.set_axis_off()
    scene.set_proj_type("ortho")
    scene.view_init(elev=elevation, azim=azimuth)
    scene.set_title("전체 형상", loc="left", weight="bold", pad=8)

    top = figure.add_subplot(layout[0, 3:], facecolor="#e6edf4")
    map_plot = top.tripcolor(g_xyz[:, 0], g_xyz[:, 1], g_xyz[:, 2], triangles=groove.faces,
                            shading="gouraud", cmap="viridis", vmin=0., vmax=11.)
    for profile, inner in zip(model.prism_profiles[:2], (2, 3), strict=True):
        line = r.workpiece(profile[:, inner]) * 1000
        top.plot(line[:, 0], line[:, 1], color="#63788d", lw=1.2)
    top.plot(*tips[:, :2].T, "--", color="#e6ecef", lw=1.1)
    for label, tip, color in zip(("START", "GOAL"), tips, TIP_COLORS, strict=True):
        top.scatter(*tip[:2], s=53, c=color, ec="white", linewidth=1, zorder=4)
        top.annotate(label, tip[:2], xytext=(0, 10), textcoords="offset points", ha="center", color="#122a41", size=9)
    top.set(xlim=(mins[0] - 8, maxs[0] + 8), ylim=(g_xyz[:, 1].min() - 6, g_xyz[:, 1].max() + 7),
            xlabel="이음매 길이 방향 X (mm)", ylabel="횡방향 Y (mm)")
    top.set_title("실측 홈과 루트비드 · 위에서 본 높이", loc="left", weight="bold", pad=8)
    colorbar = figure.colorbar(map_plot, ax=top, pad=.022, aspect=19, shrink=.88)
    colorbar.set_label("높이 Z (mm)")

    scan_along = ((preview.wire_points - r.corrected[0]) @ r.axes[:, 0] /
                  ((r.corrected[1] - r.corrected[0]) @ r.axes[:, 0])) * r.length
    sections = (("START", scan_along[0]), ("중앙", r.length / 2), ("GOAL", scan_along[1]))
    for i, (label, station) in enumerate(sections):
        ax = figure.add_subplot(layout[1, i*2:(i+1)*2], facecolor="white")
        section, outlines = model.section(station)
        for polygon, color in zip(outlines, MODEL_COLORS, strict=False):
            ax.fill(*(polygon[:, 1:] * 1000).T, facecolor=(*color, .27), edgecolor="#63788d", lw=1.)
        ax.plot(*(section[:, 1:] * 1000).T, color="#00859f", lw=1.8, marker=".", ms=2.2, zorder=3)
        if i != 1:
            tip = tips[i // 2]
            ax.scatter(*tip[1:], s=51, c=TIP_COLORS[i // 2], edgecolor="white", zorder=4)
            ax.annotate(f"Z {tip[2]:.1f}", tip[1:], xytext=(4, -15), textcoords="offset points", size=9)
        ax.set(xlim=(g_xyz[:, 1].min() - 5, g_xyz[:, 1].max() + 5), ylim=(-2.2, 13), xlabel="횡방향 Y (mm)")
        ax.set_title(label, loc="left", weight="bold", pad=7)
        if i == 0:
            ax.set_ylabel("높이 Z (mm)")
        ax.grid(color="#d9e4ec", linewidth=.65, alpha=.8)
        ax.set_axisbelow(True)
    for ax in figure.axes[1:]:
        for spine in ax.spines.values():
            spine.set_color("#b4c5d3")
    width_a, width_b = design["plate_widths_mm"]
    backing_note = f" · 뒷댐재 {backing:g} × {design['backing_thickness_mm']:g} mm" if design.get("backing") else ""
    figure.text(.056, .071, f"회색 · 설계 보완   모재 {design['thickness_mm']:g}T   판 폭 {width_a:g} / {width_b:g} mm"
                f"   베벨 {design['bevel_angle_deg']:g}°{backing_note}", color="#405466", fontsize=10)
    dimensions = estimate["groove"]
    figure.text(.056, .042, f"청록색 · 레이저 단면   개구폭 {dimensions['opening_mm']:.2f} mm   "
                f"스캔 길이 {dimensions['length_scanned_mm']:.2f} / 설계 {estimate['specimen']['weld_length_mm']:g} mm"
                "   빈 영역 · 레이저 관측 공백",
                color="#405466", fontsize=10)
    figure.savefig(path, dpi=165, facecolor=figure.get_facecolor())
    plt.close(figure)


def view_model(position, number, preview, model):
    import rclpy
    from builtin_interfaces.msg import Time
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from tf2_ros import StaticTransformBroadcaster
    from visualization_msgs.msg import Marker, MarkerArray

    from construct_robot.nodes.scan_estimate_markers import PLATE_FRAME, _marker, _pt, plate_pass_markers, plate_transforms

    def name(frame):
        return frame.replace(PLATE_FRAME, MODEL_FRAME).replace("plate_pass/", f"{MODEL_FRAME}/")

    def triangle_marker(piece, color):
        marker = _marker(piece.name, 0, Marker.TRIANGLE_LIST, color, (1., 1., 1.), Time())
        marker.header.frame_id = MODEL_FRAME
        marker.points = [_pt(xyz) for xyz in piece.vertices[piece.faces].reshape(-1, 3)]
        return marker

    def display(title, topic, enabled):
        return dict(Class="rviz_default_plugins/MarkerArray", Name=title, Enabled=enabled, Value=enabled,
                    Topic={"Depth": 1, "Durability Policy": "Transient Local", "History Policy": "Keep Last",
                           "Reliability Policy": "Reliable", "Value": topic})

    config = Path(__file__).resolve().parents[1] / "construct_moveit_config/config/plate_workpiece.rviz"
    preset = yaml.safe_load(config.read_text())
    manager = preset["Visualization Manager"]
    grid, axes, _, _, tf = manager["Displays"]
    axes["Reference Frame"] = MODEL_FRAME
    tf["Frames"] = {name(frame): value for frame, value in tf["Frames"].items()}
    topics = [MARKER_TOPIC + "/" + layer for layer in ("solids", "groove", "plate_tops", "targets")]
    manager["Displays"] = [grid, axes, display("Modelled plates and backing", topics[0], True),
                           display("Measured groove and root bead", topics[1], True),
                           display("Measured plate tops", topics[2], False),
                           display(f"{position} P{number} wire and TCP", topics[3], True), tf]
    manager["Global Options"]["Fixed Frame"] = MODEL_FRAME
    manager["Views"]["Current"].update({"Distance": .58, "Pitch": .73, "Yaw": 2.18, "Target Frame": MODEL_FRAME})

    layers = [MarkerArray(markers=[triangle_marker(piece, color) for piece, color in zip(model.solids, MODEL_COLORS)]),
              MarkerArray(markers=[triangle_marker(model.measured_groove, (.05, .76, .9))]),
              MarkerArray(markers=[triangle_marker(model.measured_plates, (.28, .56, .65))]),
              plate_pass_markers(Time(), position, number, preview.wire_points, model.registration.axes[:, 2], show_axes=True)]
    for marker in layers[-1].markers:
        marker.header.frame_id = name(marker.header.frame_id)
    rclpy.init(args=[])
    node = rclpy.create_node("plate_scan_reconstruction")
    with TemporaryDirectory(prefix="plate-scan-rviz-") as scratch:
        view = Path(scratch) / "specimen_reconstruction.rviz"
        view.write_text(yaml.safe_dump(preset, sort_keys=False))
        broadcaster = StaticTransformBroadcaster(node)
        transforms = plate_transforms(preview, model.registration)
        for transform in transforms:
            transform.header.frame_id = name(transform.header.frame_id)
            transform.child_frame_id = name(transform.child_frame_id)
        broadcaster.sendTransform(transforms)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        publishers = [node.create_publisher(MarkerArray, topic, qos) for topic in topics]
        for publisher, layer in zip(publishers, layers, strict=True):
            publisher.publish(layer)
        rviz = subprocess.Popen(["rviz2", "-d", str(view), "--ros-args", "-r", "__node:=plate_reconstruction_rviz"],
                                stdin=subprocess.DEVNULL)
        print(f"Reconstruction RViz PID {rviz.pid} · {preview.scan.name}", flush=True)
        try:
            while rclpy.ok() and rviz.poll() is None:
                rclpy.spin_once(node, timeout_sec=.3)
        except KeyboardInterrupt:
            pass
        finally:
            if rviz.poll() is None:
                rviz.terminate()
            node.destroy_node()
            rclpy.try_shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--position", default="1G", choices=("1G", "3G"))
    parser.add_argument("--pass", type=int, dest="number")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--rviz", action="store_true")
    args = parser.parse_args()
    if not args.out and not args.rviz:
        parser.error("specify --out or --rviz")
    number, preview, estimate, design, backing, model = active_scan(args.position, args.number)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        draw_snapshot(args.out / "specimen.png", args.position, number, preview, estimate, design, backing, model)
        export_mesh(args.out / "specimen.glb", model, preview, args.position, number)
        print(f"{preview.scan.name}: {len(model.measured_groove.faces)} groove triangles · {args.out}", flush=True)
    if args.rviz:
        view_model(args.position, number, preview, model)


if __name__ == "__main__":
    main()
