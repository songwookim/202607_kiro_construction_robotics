#!/usr/bin/env python3
"""Select flat-plate scan views with the Hongik optical screen and isolated fake MoveIt."""

import argparse
import itertools
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from construct_robot.application import plate_weld
from construct_robot.application.direct_scan import scan_setup_check
from construct_robot.application.scan_four_pass import ik_seed
from construct_robot.core.plate_motion import check_plate_joint_path
from construct_robot.core.scan_reference import matrix_quat
from construct_robot.io.scan_calib import kiro_calib_path, kiro_calib_path_3g
from construct_robot.io.scan_paths import scan_results_root, scan_results_root_3g
from construct_robot.io.teaching_yaml import atomic_yaml, teaching_config_dir
from construct_robot.nodes.robot_model import planning_frame_chain
from scan_core.g1core.end_faces import THETA_TRI_DEG
from scan_core.sensor_model import VC_NANO_3DZ_LARGE as SENSOR
from scan_l0.joint_scan_plan import plan
from scan_l0.joint_scan_views import OpticalScreen

THICKNESS_M = .010
GAP_M = .005
BEVEL_DEG = 30
WIDTH_M = .300
BACKING_WIDTH_M = .035
BACKING_THICKNESS_M = .010
END_OVERTRAVEL_M = .025


def plate_scene(ends, axes, side):
    """Two finite plate prisms and backing in a single-bevel configuration."""
    width, half_gap, thick = WIDTH_M, GAP_M / 2, THICKNESS_M
    bevel_top = -half_gap - thick * math.tan(math.radians(BEVEL_DEG))
    faces = {
        "plate_square": [(half_gap, 0), (width, 0), (width, thick), (half_gap, thick)],
        "plate_bevel": [(-width, 0), (-half_gap, 0), (bevel_top, thick), (-width, thick)],
        "plate_backing": [(-BACKING_WIDTH_M / 2, -BACKING_THICKNESS_M), (BACKING_WIDTH_M / 2, -BACKING_THICKNESS_M),
                          (BACKING_WIDTH_M / 2, 0), (-BACKING_WIDTH_M / 2, 0)],
    }
    pieces = []
    for name, cross_section in faces.items():
        vertices = [origin + side * w * axes[:, 1] + z * axes[:, 2]
                    for origin in ends for w, z in cross_section]
        pieces.append(dict(id=name, vertices_m=np.asarray(vertices).tolist()))
    return dict(frame="World", pieces=pieces)


def optical_candidates(position, spec, scene, design, optical_to_tcp, measured_rotation):
    """Run the bundle's exact finite-face geometric screen on the virtual plate."""
    near, far = SENSOR.z_nominal_mm
    camera_offset = -math.tan(math.radians(THETA_TRI_DEG)) * (near + far) * .0005
    model = dict(source="VC_nano3D-Z Large nominal fan and Hongik camera offset", z_window_mm=[near, far],
                 fan_b=SENSOR.fov_slope / (SENSOR.n_columns - 1),
                 z0_m=-SENSOR.fov_intercept * .001 / SENSOR.fov_slope, cam_y_m=camera_offset,
                 columns=SENSOR.n_columns)
    screen = OpticalScreen(spec, scene, design, model, station_step_m=.050, face_samples=6)
    bundle = SimpleNamespace(record={"robot": {"base_frame": "World"}, "calibration_id": "v5"},
                             T_flange_opt=np.linalg.inv(optical_to_tcp), identity="virtual-plate")
    square_view = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
    angles = itertools.product(range(-32, 33, 8), range(-40, 41, 8), (-16, 0, 16, 164, 180, 196))
    rotations = (Rotation.from_euler("xyz", turn, degrees=True).as_matrix() @ square_view for turn in angles)
    distances = (.340, .370, .400, .430, .460, .490, .510)
    if position == "1G":
        # Leave depth margin below the plate for real fixture-height variation.
        distances = (.340, .370, .400, .430, .460, .470)
        shallow = (
            Rotation.from_rotvec(math.radians(tilt) * np.array([math.cos(azimuth), math.sin(azimuth), 0.]))
            .as_matrix() @ square_view
            for tilt in (24, 26, 28) for azimuth in map(math.radians, (90, 105, 120))
        )
        rotations = itertools.chain(rotations, shallow)
    for rotation in itertools.chain((measured_rotation,), rotations):
        for distance in distances:
            view = dict(R_joint_opt=rotation.tolist(), standoff_m=distance, end_margin_m=END_OVERTRAVEL_M,
                        end_tab_piece_ids=[], lift_m=.030, speed_mps=.030, accel_mps2=.2, profile_fps=150)
            route = plan(spec, scene, design, bundle, view)
            score = screen.evaluate(route)
            if score["geometrically_visible"]:
                yield route, score


def nearby_ik(chain, tcp, seed):
    positions = np.array(ik_seed(chain, tcp[:3, 3], matrix_quat(tcp[:3, :3]), seed, iterations=45))
    return positions + 2 * np.pi * np.round((seed - positions) / (2 * np.pi))


def motion_candidate(chain, route, scan_seed, optical_to_tcp):
    c, d = [np.array(route["optical"][end]) @ optical_to_tcp for end in ("from_m", "to_m")]
    q = scan_seed
    samples = []
    for target in np.linspace(c, d, 9):
        q = nearby_ik(chain, target, q)
        samples.append(q)
    check_plate_joint_path(chain.joint_names, samples)
    for q in samples:
        if np.any(q <= chain.lower) or np.any(q >= chain.upper):
            raise ValueError("joint limit")
    return samples


class VirtualMoveIt:
    def __init__(self):
        import rclpy
        from moveit_msgs.srv import ApplyPlanningScene, GetCartesianPath, GetStateValidity
        from rcl_interfaces.srv import GetParameters

        if os.environ.get("ROS_DOMAIN_ID") != "92" or os.environ.get("ROS_LOCALHOST_ONLY") != "1":
            raise RuntimeError("Run the virtual scene checker in its isolated fake-hardware ROS domain 92.")
        rclpy.init()
        self.ros = rclpy
        self.node = rclpy.create_node("plate_scan_virtual_check")
        self.apply = self.node.create_client(ApplyPlanningScene, "/apply_planning_scene")
        self.validity = self.node.create_client(GetStateValidity, "/check_state_validity")
        self.cartesian = self.node.create_client(GetCartesianPath, "/compute_cartesian_path")
        description = self.node.create_client(GetParameters, "/robot_state_publisher/get_parameters")
        reply = self.call(description, GetParameters.Request(names=["robot_description"]))
        self.urdf = reply.values[0].string_value
        plugins = ElementTree.fromstring(self.urdf).findall("ros2_control/hardware/plugin")
        if not plugins or any(p.text != "mock_components/GenericSystem" for p in plugins):
            raise RuntimeError("The selected planning domain does not contain the fake-hardware robot.")

    def call(self, client, request):
        if not client.wait_for_service(timeout_sec=3):
            raise RuntimeError("The isolated MoveIt planning scene is unavailable.")
        future = client.call_async(request)
        self.ros.spin_until_future_complete(self.node, future, timeout_sec=3)
        if not future.done():
            raise RuntimeError("The isolated MoveIt planning scene did not answer.")
        return future.result()

    def scene(self, scene):
        from geometry_msgs.msg import Point, Pose, Quaternion
        from moveit_msgs.msg import CollisionObject
        from moveit_msgs.srv import ApplyPlanningScene
        from shape_msgs.msg import Mesh, MeshTriangle

        request = ApplyPlanningScene.Request()
        request.scene.is_diff = True
        for solid in scene["pieces"]:
            points = np.asarray(solid["vertices_m"])
            hull = ConvexHull(points)
            mesh = Mesh(vertices=[Point(x=float(x), y=float(y), z=float(z)) for x, y, z in points])
            mesh.triangles = [MeshTriangle(vertex_indices=face.tolist()) for face in hull.simplices]
            obj = CollisionObject(id=solid["id"], operation=CollisionObject.ADD, meshes=[mesh],
                                  mesh_poses=[Pose(orientation=Quaternion(w=1.0))])
            obj.header.frame_id = "World"
            request.scene.world.collision_objects.append(obj)
        if not self.call(self.apply, request).success:
            raise RuntimeError("Could not set the virtual specimen geometry.")

    def check(self, names, paths):
        from moveit_msgs.srv import GetStateValidity

        checked = 0
        for path in paths:
            for a, b in zip(path, path[1:]):
                count = max(2, int(math.ceil(np.max(abs(np.degrees(b - a))) / 2.0)) + 1)
                for q in np.linspace(a, b, count):
                    request = GetStateValidity.Request(group_name=plate_weld.GROUP)
                    request.robot_state.is_diff = True
                    request.robot_state.joint_state.name = names
                    request.robot_state.joint_state.position = q.tolist()
                    response = self.call(self.validity, request)
                    checked += 1
                    if not response.valid:
                        return checked, [(c.contact_body_1, c.contact_body_2) for c in response.contacts]
        return checked, None

    def check_sweep(self, names, route, samples, optical_to_tcp):
        from geometry_msgs.msg import Point, Pose, Quaternion
        from moveit_msgs.srv import GetCartesianPath

        poses = []
        for end in ("from_m", "to_m"):
            tcp = np.array(route["optical"][end]) @ optical_to_tcp
            poses.append(Pose(position=Point(**dict(zip("xyz", tcp[:3, 3].tolist()))),
                              orientation=Quaternion(**dict(zip("xyzw", matrix_quat(tcp[:3, :3]).tolist())))))
        points = 0
        for start, end, seed in ((poses[0], poses[1], samples[0]), (poses[1], poses[0], samples[-1])):
            request = GetCartesianPath.Request(header=self.node_header(), group_name=plate_weld.GROUP,
                                               link_name="right_manipulator_ee_point", waypoints=[start, end],
                                               max_step=.002, avoid_collisions=True)
            request.start_state.is_diff = True
            request.start_state.joint_state.name = names
            request.start_state.joint_state.position = seed.tolist()
            response = self.call(self.cartesian, request)
            if response.fraction < .999:
                raise ValueError(f"MoveIt only planned {response.fraction:.1%} of the sweep")
            path = response.solution.joint_trajectory
            check_plate_joint_path(path.joint_names, [point.positions for point in path.points])
            points += len(path.points)
        return points

    def node_header(self):
        from std_msgs.msg import Header

        return Header(frame_id="World", stamp=self.node.get_clock().now().to_msg())


def select(position, virtual, scan_dir):
    robot = ElementTree.fromstring(virtual.urdf)
    for tag in robot.findall("ros2_control"):
        robot.remove(tag)
    for link in robot.findall("link"):
        for child in list(link):
            link.remove(child)
    chain = planning_frame_chain(ElementTree.tostring(robot), "World", plate_weld.GROUP)
    calib = kiro_calib_path() if position == "1G" else kiro_calib_path_3g()
    optical_to_tcp = np.linalg.inv(plate_weld.tcp_from_optical(calib, virtual.urdf))
    measured = plate_weld.load_scan_geometry(scan_dir)
    frame = measured["frame"]
    axes = np.column_stack((frame.u, frame.w, frame.n))
    side = -measured["bevel_sign_w"]
    ends = measured["ends"] + side * GAP_M * .5 * axes[:, 1]
    scene = plate_scene(ends, axes, side)
    spec = dict(id=position, frame=dict(root_design_base_m=ends, normal_base=axes[:, 2],
                                       square_side_base=side * axes[:, 1]))
    design = dict(groove=dict(root_gap_mm=GAP_M * 1000, thickness_mm=THICKNESS_M * 1000, bevel_angle_deg=BEVEL_DEG),
                  measured_from=dict(backing="plate_backing", bevel="plate_bevel", square_face="plate_square"))
    meta = json.loads((scan_dir / "scan.json").read_text())
    seed_map = meta["scan_start_tcp"]["joints_rad"]
    scan_seed = np.asarray([seed_map[name] for name in chain.joint_names], float)
    reference_mm = float(scan_setup_check(scan_dir, calibrated=position == "1G")["values"]["standoff_mm"])
    with np.load(scan_dir / "scan.npz") as data:
        frames = data["T_world_optical"]
        measured_rotation = axes.T @ frames[len(frames) // 2, :3, :3]
    candidates = []
    optical_count = 0
    for route, score in optical_candidates(position, spec, scene, design, optical_to_tcp, measured_rotation):
        optical_count += 1
        try:
            path = motion_candidate(chain, route, scan_seed, optical_to_tcp)
        except ValueError:
            continue
        view = route["view"]
        normal_angle = math.degrees(math.acos(np.clip(-np.asarray(view["R_joint_opt"])[2, 2], -1., 1.)))
        # Compare optical support, distance from a successful scan and the angle to the plate.
        key = abs(view["standoff_m"] * 1000 - reference_mm) / 100 + .015 * normal_angle - 2 * score["min_projected_support"]
        candidates.append((key, route, score, path, normal_angle))
    print(f"{position}: {optical_count} optical, {len(candidates)} continuous-IK candidates", flush=True)
    virtual.scene(scene)
    for rank, (_, route, optics, path, normal_angle) in enumerate(sorted(candidates, key=lambda v: v[0]), 1):
        samples, contacts = virtual.check(chain.joint_names, [path])
        if contacts is not None:
            if rank <= 8:
                print(f"{position} candidate {rank}: {route['view']['standoff_m']:.3f} m, "
                      f"blocked at sample {samples}: {contacts}", flush=True)
            continue
        try:
            cartesian_points = virtual.check_sweep(chain.joint_names, route, path, optical_to_tcp)
        except ValueError as error:
            print(f"{position} candidate {rank}: {error}", flush=True)
            continue
        view = route["view"]
        a, b = route["optical_origin_station_m"]
        record = dict(nominal_axis_world=frame.u.tolist(), nominal_normal_world=frame.n.tolist(),
                      optical_orientation_xyzw=matrix_quat(np.array(view["R_joint_opt"])).tolist(),
                      standoff_mm=round(view["standoff_m"] * 1000),
                      end_offsets_mm=[round(a * 1000, 3), round((b - route["weld_interval_m"][1]) * 1000, 3)],
                      simulation=dict(rank=rank, optical_points_tested=optics["samples"],
                                      face_station_groups=len(optics["groups"]),
                                      minimum_projected_support=round(optics["min_projected_support"], 3),
                                      collision_samples=samples,
                                      cartesian_waypoints=cartesian_points,
                                      ray_angle_from_normal_deg=round(normal_angle, 2),
                                      virtual_seam_length_mm=round(route["weld_interval_m"][1] * 1000, 2),
                                      reference_scan=scan_dir.name, reference_standoff_mm=round(reference_mm, 1)))
        print(position, record, flush=True)
        return record
    raise RuntimeError(f"No {position} candidate satisfied the optical, continuity and sampled collision checks.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference-1g", type=Path, default=scan_results_root() / "20261105-234128_scan")
    parser.add_argument("--reference-3g", type=Path, default=scan_results_root_3g() / "20261113-204908_scan")
    args = parser.parse_args()
    virtual = VirtualMoveIt()
    try:
        views = {position: select(position, virtual, source) for position, source in
                 (("1G", args.reference_1g), ("3G", args.reference_3g))}
    finally:
        virtual.node.destroy_node()
        virtual.ros.shutdown()
    atomic_yaml(args.out, dict(schema="construct_robot.plate_scan_views/2",
                              specimen=dict(thickness_mm=THICKNESS_M * 1000, root_gap_mm=GAP_M * 1000,
                                            bevel_deg=BEVEL_DEG, plate_width_mm=WIDTH_M * 1000,
                                            backing_width_mm=BACKING_WIDTH_M * 1000,
                                            backing_thickness_mm=BACKING_THICKNESS_M * 1000,
                                            end_overtravel_mm=END_OVERTRAVEL_M * 1000),
                              views=views))


if __name__ == "__main__":
    main()
