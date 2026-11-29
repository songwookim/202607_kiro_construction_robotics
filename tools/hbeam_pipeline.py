"""KIRO site setup and command-line entry point for the Hongik H-beam delivery."""

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import yaml


PROJECT = Path(__file__).resolve().parents[1]
SCAN_CONSTRAINTS = PROJECT / "construct_description/config/hbeam_robot_constraints.yaml"
WELD_REFERENCES = PROJECT / "construct_description/config/hbeam_3g_weld_references.yaml"
TOP_FLANGE_GEOMETRY = PROJECT / "construct_description/config/hbeam_top_flange_10t.json"
SCAN_STATUS = "/hongik_fine_sensing/hongik_auto_teach_server/status"
SCAN_ACTION_STATUS = "/hongik_fine_sensing/scan_back_forth/_action/status"
MOVING = {"run", "arrive", "leave"}
UPSTREAM = {"teach", "place", "run", "estimate", "touch", "arrive", "leave"}
PLACEMENT_STEPS = {"record-landmark", "fit-placement", "apply-placement"}
SCAN_WELD_STEPS = {"weld-reference", "weld-record", "weld-fit", "weld-targets", "weld-estimate"}


def read_yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def write_file(path, content):
    if path.is_file() and path.read_bytes() == content:
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(content)
    Path(stream.name).replace(path)


def write_yaml(path, data):
    write_file(path, yaml.safe_dump(data, sort_keys=False, allow_unicode=True).encode())


def seed_yaml(path, default):
    if not path.exists():
        write_yaml(path, default)


def top_flange_design(model_path, output_dir):
    """Use the 10 mm upper flange geometry from the local v5 workpiece."""
    source = Path(model_path).expanduser().resolve()
    original = source.read_bytes()
    model = json.loads(original)
    joint = model["joints"]["top_flange"]
    if joint["groove"]["thickness_mm"] == 10.0:
        return source
    overlay = json.loads(TOP_FLANGE_GEOMETRY.read_text(encoding="utf-8"))
    pieces = {piece["id"]: piece for piece in model["pieces"]}
    if (model["id"] != overlay["base_model"] or joint["groove"]["thickness_mm"] != 13.0
            or not overlay["vertices_m"].keys() <= pieces.keys()):
        raise ValueError(f"1G 모재 두께 10 mm의 H형강 설계 모델이 필요합니다 ({source})")
    joint["groove"].update(overlay["groove"])
    joint["section_centroid_offset_m"] = overlay["section_centroid_offset_m"]
    for name, vertices in overlay["vertices_m"].items():
        pieces[name]["vertices_m"] = vertices
    model["id"] += "_1g_10t"
    model["source"]["top_flange_10t"] = {
        "base_design": {"path": str(source), "sha256": hashlib.sha256(original).hexdigest()},
        "rule": "Local v5 10 mm top flange trim above the existing root and backing surface",
    }
    content = (json.dumps(model, indent=1) + "\n").encode()
    target = Path(output_dir) / f"hbeam_design_model_1g_10t_{hashlib.sha256(content).hexdigest()[:12]}.json"
    write_file(target, content)
    return target


def top_flange_setup(setup_path, output_dir):
    from ament_index_python.packages import get_package_share_directory
    from hongik_scan_ros.kiro_case import design_model_path

    path = Path(setup_path).expanduser().resolve()
    setup = read_yaml(path)
    source = design_model_path(setup, path, SimpleNamespace(package_share=get_package_share_directory))
    model = top_flange_design(source, output_dir)
    if model != source.resolve():
        setup["assembly"]["design_model"] = str(model)
        setup["assembly"]["source"] += "; KIRO 1G base plate 10 mm as modelled in the v5 URDF"
        content = yaml.safe_dump(setup, sort_keys=False, allow_unicode=True).encode()
        path = Path(output_dir) / f"hbeam_setup_1g_10t_{hashlib.sha256(content).hexdigest()[:12]}.yaml"
        write_file(path, content)
    return path, model


def prepare_endpoint_estimator(adapter, source, staging):
    """Install the optional endpoint kernels outside the ROS workspace build."""
    target = adapter / "endpoint_estimator"
    target.mkdir(exist_ok=True)
    package = source / "scan_stack/scan_l0/scan_l0"
    patches = {"joint_section.py": "hongik_hbeam_endpoint_search.patch",
               "design_placement.py": "hongik_hbeam_web_extent.patch",
               "reference_visibility.py": "hongik_hbeam_endpoint_visibility.patch",
               "joint_rescan.py": "hongik_hbeam_cap_surface.patch"}
    apply_adapter_patches(package, staging, patches)
    runner = PROJECT / "tools/hbeam_lateral_native.py"
    library = staging / "hbeam_lateral_costs.so"
    compiler = shutil.which("c++")
    if compiler:
        result = subprocess.run([compiler, "-std=c++17", "-O3", "-ffp-contract=off", "-shared", "-fPIC",
                                 str(PROJECT / "tools/hbeam_lateral_costs.cpp"), "-o", str(library)], check=False)
        if result.returncode == 0:
            library.replace(target / library.name)
        else:
            (target / library.name).unlink(missing_ok=True)
    else:
        (target / library.name).unlink(missing_ok=True)
    for name in patches:
        (staging / name).replace(target / name)
    write_file(target / runner.name, runner.read_bytes())
    refresh_cap_surface(target)


def refresh_cap_surface(target):
    """Keep the isolated post-weld estimator on the same cap geometry as the GUI."""
    cap_surface = PROJECT / "construct_robot/construct_robot/core/hbeam_cap_surface.py"
    write_file(target / cap_surface.name, cap_surface.read_bytes())


def apply_adapter_patches(package, staging, patches):
    for name, patch in patches.items():
        subprocess.run(["patch", "--batch", "--forward", "--silent", "-o", str(staging / name),
                        str(package / name), str(PROJECT / "tools" / patch)], check=True)


def prepare_motion_planner(adapter, source, staging):
    package = source / "scan_stack/scan_l0/scan_l0"
    patches = {"scan_back_forth.py": "hongik_hbeam_scan_planning.patch",
               "move_plan.py": "hongik_hbeam_approach_math.patch"}
    apply_adapter_patches(package, staging, patches)
    target = adapter / "scan_l0"
    target.mkdir(exist_ok=True)
    for name in patches:
        (staging / name).replace(target / name)
    # Resolve the remaining scan_l0 modules in the pinned upstream package.
    init = (package / "__init__.py").read_bytes()
    write_file(target / "__init__.py", init + b"\nfrom pkgutil import extend_path\n__path__ = extend_path(__path__, __name__)\n")


def prepare_adapter(prefix, source):
    """Deploy the KIRO adaptations beside the verified upstream source tree."""
    package = source / "scan_stack/hongik_scan_ros/hongik_scan_ros"
    target = prefix / "kiro_adapter/hongik_scan_ros"
    target.parent.mkdir(exist_ok=True)
    changes = {
        "lab_hbeam_arrive.py": "hongik_hbeam_kiro_ik.patch",
        "transit.py": "hongik_hbeam_gui_wait_transit.patch",
        "kiro_teach.py": "hongik_hbeam_kiro_teach.patch",
        "lab_hbeam.py": "hongik_hbeam_capture_only.patch",
        "lab_hbeam_touch.py": "hongik_hbeam_touch_candidate.patch",
        "kiro_cable_collision.py": "hongik_hbeam_moveit_cable.patch",
        "scan_back_forth_client.py": "hongik_hbeam_scan_client.patch",
        "moveit_adapter.py": "hongik_hbeam_preview_moveit.patch",
        "auto_teach_server.py": "hongik_hbeam_preview_server.patch",
    }
    with TemporaryDirectory(dir=target.parent) as temp:
        prepare_endpoint_estimator(target.parent, source, Path(temp))
        prepare_motion_planner(target.parent, source, Path(temp))
        apply_adapter_patches(package, Path(temp), changes)
        if target.exists():
            for name in changes:
                (Path(temp) / name).replace(target / name)
        else:
            staged = Path(temp) / target.name
            shutil.copytree(package, staged)
            for name in changes:
                (Path(temp) / name).replace(staged / name)
            staged.replace(target)


def prepare(site, source):
    """Seed editable site inputs once and refresh the platform and programmes."""
    import numpy as np
    from scan_core.fk_urdf import chain_from_joints, parse_urdf_joints_root
    from scipy.spatial.transform import Rotation

    site.parent.mkdir(parents=True, exist_ok=True)
    cfg = source / "scan_stack/hongik_scan_ros/config"
    shipped = cfg / "kiro/hbeam_site"
    urdf = ET.parse(PROJECT / "construct_description/urdf_0528/construct_robot_0528_hongik_v5.urdf").getroot()
    joints = parse_urdf_joints_root(urdf)
    platform = read_yaml(cfg / "hongik_kiro_hbeam.yaml")
    p = platform["/**"]["ros__parameters"]
    base = p["base_frame"]
    tcp = p["kiro"]["tcp_frame"]
    flange = p["flange_frame"]

    def fixed_transform(parent, child):
        chain = chain_from_joints(joints, parent, child)
        if chain.movable_joints:
            raise ValueError(f"Expected a fixed transform from {parent} to {child}")
        return chain.fk([])

    wire_tip = fixed_transform(tcp, "hongik_wire_tip")[:3, 3]
    wire_mm = float(wire_tip[2]) * 1000
    world = p["gravity"]["frame"]
    placement_tf = np.linalg.solve(fixed_transform(world, base), fixed_transform(world, "hongik_hbeam_link"))
    placement = read_yaml(shipped / "placement.yaml")
    placement.update(placeholder=True, source="Nominal position from local v5 URDF, not a site measurement")
    placement["model_in_base"] = {
        "translation_m": placement_tf[:3, 3].tolist(),
        "rpy_deg": Rotation.from_matrix(placement_tf[:3, :3]).as_euler("xyz", degrees=True).tolist(),
    }
    layout = read_yaml(shipped / "arrival.yaml")
    wire = read_yaml(shipped / "wire_tip_offset.yaml")
    wire.update(method="Nominal stickout from local v5 URDF", tip_tcp_m=wire_tip.tolist(),
                stickout_mm_at_calibration=wire_mm, stickout_mm=wire_mm, computed="local_v5_nominal")
    setup = read_yaml(shipped / "kiro_setup_hbeam.yaml")
    model = cfg / "kiro/hbeam/hbeam_design_model.json"
    setup["assembly"]["design_model"] = str(model)
    mount = source / "scan_stack/eoat_description/calib/eoat2_mount_kiro.yaml"
    for name, data in (("placement.yaml", placement), ("arrival.yaml", layout), ("wire_tip_offset.yaml", wire),
                       ("kiro_setup_hbeam.yaml", setup), ("eoat2_mount.yaml", read_yaml(mount))):
        seed_yaml(site.parent / name, data)
    seed_yaml(site, {
        "schema": "hongik.hbeam_site/1", "name": "kiro_site",
        "platform_config": "platform.yaml", "placement": "placement.yaml",
        "setup": "kiro_setup_hbeam.yaml", "design_model": str(model),
        "arrival": "arrival.yaml", "calib_file": "eoat2_mount.yaml",
        "scan_standoff_mm": 360.0,
    })
    site_data = read_yaml(site)
    configured_wire = read_yaml(site.parent / "wire_tip_offset.yaml")
    if math.dist(configured_wire["tip_tcp_m"], wire_tip) > 1e-6:
        raise ValueError("wire_tip_offset.yaml and hongik_wire_tip in the v5 URDF disagree")

    p["execution"] = {"unattended": False, "source": "KIRO supervised H-beam procedure"}
    p["moveit_jtc"]["hardware_mode_check"] = True
    if "sensor_ip" in site_data:
        p["sensor"]["ip"] = str(site_data["sensor_ip"])
    if "scan_standoff_mm" in site_data:
        distance = float(site_data["scan_standoff_mm"])
        if not p["sensor"]["z_valid_mm"][0] <= distance <= p["sensor"]["z_valid_mm"][1]:
            raise ValueError("scan_standoff_mm must be inside the profiler's configured range")
        p["scan_defaults"]["standoff_m"] = distance / 1000
    p["kiro"]["robot_constraints"] = str(cfg / p["kiro"]["robot_constraints"])
    p["kiro"]["pass_policy"] = "source_programme"
    p["kiro"].pop("pass_policy_config", None)
    p["kiro"]["tool_links"] = [name for name in (
        "hongik_eoat_bracket_link", "hongik_eoat_scanner_link", "hongik_torch_body_link",
        "hongik_gas_nozzle_link", "hongik_contact_tip_link", "hongik_torch_cable", "hongik_welding_wire_link",
    ) if urdf.find(f"link[@name='{name}']/collision") is not None]
    programme = p["kiro"]["programme"]
    programme.pop("by_position", None)
    programme["by_joint"] = {joint: f"{site_data['name']}_source_hbeam_{joint}.json" for joint in ("top_flange", "web")}
    programme["wire_tip_offset"] = "wire_tip_offset.yaml"
    wrist = "right_manipulator_link6"
    transform = np.linalg.solve(fixed_transform(wrist, flange), fixed_transform(wrist, tcp))
    p["weld_torch"]["flange_from_tcp"] = {
        "xyz_m": transform[:3, 3].tolist(),
        "quat_xyzw": Rotation.from_matrix(transform[:3, :3]).as_quat().tolist(),
        "source": "Local construct_robot_0528_hongik_v5.urdf",
        "status": "Nominal EOAT2 TCP",
    }
    # The active robot already supplies the complete EOAT2 collision geometry.
    p["safety"].pop("tool_body_mesh", None)
    p["safety"].pop("tool_body_boxes", None)
    p.pop("excluded_robot_links", None)
    p.pop("excluded_robot_links_source", None)
    write_yaml(site.parent / site_data["platform_config"], platform)
    return subprocess.call([sys.executable, "-m", "hongik_scan_ros.lab_hbeam", "programmes"])


def live_model(cfg, timeout):
    from hongik_scan_ros.lab_hbeam import robot_description

    xml, *_ = robot_description(cfg["moveit_jtc"]["robot_description_topic"], timeout,
                                base_frame=cfg["base_frame"], gravity_frame=cfg["gravity"]["frame"])
    return xml, checked_model(xml)


def checked_model(xml):
    robot = ET.fromstring(xml)
    beam = robot.find("link[@name='hongik_hbeam_link']")
    shared_scene = os.environ.get("HONGIK_HBEAM_SHARED_SCENE") == "1"
    if robot.get("name") != "construct_robot_0528_hongik_v5" or beam is None:
        raise ValueError("H-beam sensing requires the active hongik_v5 robot model")
    if beam.findall("collision") and not shared_scene:
        raise ValueError("Use the H-beam tab in weld_action_gui.launch.py or start the standalone H-beam scene")
    return robot


def landmark_hardware_mode(robot):
    from hongik_scan_ros.hardware import SIMULATION_PLUGINS

    for controller in robot.findall("ros2_control"):
        if controller.find("joint[@name='right_manipulator_joint1']") is None:
            continue
        plugin = controller.findtext("hardware/plugin", "").strip()
        cb_sim = controller.findtext("hardware/param[@name='cb_simulation']", "").strip().lower()
        if plugin in SIMULATION_PLUGINS or cb_sim in {"true", "1", "yes", "on"}:
            return "simulation"
        if plugin == "rbpodo_hardware/RBPodoHardwareInterface":
            return "real"
    raise ValueError("The active right-arm landmark hardware could not be identified")


def record_touch(args, cfg, *, landmark=False, save_weld_touch=None):
    """Record the TCP at a manually touched point from the named joints and active URDF."""
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    from scan_core.fk_urdf import chain_from_joints, parse_urdf_joints_root
    from hongik_scan_ros.lab_hbeam_touch import RECORDS_SCHEMA

    xml, robot = live_model(cfg, 8.0)
    base, tcp = cfg["base_frame"], cfg["kiro"]["tcp_frame"]
    chain = chain_from_joints(parse_urdf_joints_root(robot), base, tcp)
    record = {"schema": RECORDS_SCHEMA, "base_frame": base, "tcp_frame": tcp,
              "robot_description_sha256": hashlib.sha256(xml.encode()).hexdigest(), "records": []}
    if landmark:
        from construct_robot.core.hbeam_placement import BASE_FRAME

        mode = landmark_hardware_mode(robot)
        if mode != args.expected_mode or base != BASE_FRAME:
            raise ValueError(f"Landmark capture requires {args.expected_mode} hardware in {BASE_FRAME}")
        tip_chain = chain_from_joints(parse_urdf_joints_root(robot), tcp, "hongik_wire_tip")
        if tip_chain.movable_joints or not all(math.isfinite(v) for v in args.model_mm):
            raise ValueError("Landmark capture requires a fixed wire-tip frame and finite MODEL coordinates")
        record["landmark_mode"] = mode
    target = args.records.expanduser().resolve()
    if target.exists():
        current = read_yaml(target)
        if any(current.get(k) != v for k, v in record.items() if k != "records"):
            raise ValueError(f"{target} uses different frames or robot description. Use a new records file.")
        record = current

    sample = None
    rclpy.init()
    node = rclpy.create_node("kiro_hbeam_touch_record")

    def on_state(msg):
        nonlocal sample
        values = dict(zip(msg.name, msg.position))
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        age = (node.get_clock().now().nanoseconds - stamp) / 1e9
        if 0 <= age <= 0.5 and all(name in values and math.isfinite(values[name]) for name in chain.joint_names):
            sample = [values[name] for name in chain.joint_names]

    try:
        node.create_subscription(JointState, cfg["moveit_jtc"]["joint_states_topic"], on_state, qos_profile_sensor_data)
        deadline = monotonic() + 5.0
        while sample is None and monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
        if sample is None:
            raise ValueError("No fresh joint state for the complete right-arm chain")
    finally:
        node.destroy_node()
        rclpy.shutdown()
    pose = chain.fk(sample)
    if save_weld_touch is not None:
        from construct_robot.core.hbeam_placement import fixed_transform

        saved = save_weld_touch(chain.joint_names, sample, fixed_transform(robot, "World", base) @ pose, xml)
        print(f"Recorded {args.label} in {saved}")
        return 0
    entry = {"label": args.label, "time": datetime.now().isoformat(), "T_base_tcp": pose.tolist(),
             "joints_deg": [math.degrees(angle) for angle in sample]}
    if landmark:
        entry.update(model_xyz_mm=args.model_mm, wire_tip_base_m=(pose @ tip_chain.fk([]))[:3, 3].tolist())
    record["records"].append(entry)
    target.parent.mkdir(parents=True, exist_ok=True)
    write_yaml(target, record)
    print(f"Recorded {args.label} in {target}")
    return 0


def fit_placement(args, placement, design):
    from construct_robot.core.hbeam_placement import BASE_FRAME, LANDMARKS, fit_landmarks
    from scipy.spatial.transform import Rotation

    contents = args.records.read_bytes()
    records = yaml.safe_load(contents)
    mode = records.get("landmark_mode")
    if mode not in {"real", "simulation"} or records.get("base_frame") != BASE_FRAME:
        raise ValueError("Expected H-beam landmark records in robot_base_link")
    points = {row["label"]: row for row in records["records"] if "model_xyz_mm" in row}
    if missing := set(LANDMARKS) - points.keys():
        raise ValueError(f"Record landmarks {', '.join(sorted(missing))} first")
    transform, sigma, errors = fit_landmarks(
        [points[name]["model_xyz_mm"] for name in LANDMARKS],
        [points[name]["wire_tip_base_m"] for name in LANDMARKS], args.point_sigma_mm, args.max_residual_mm,
    )
    result = read_yaml(placement)
    result.update(placeholder=mode != "real", frame=BASE_FRAME, source="KIRO v5 wire-tip landmark fit",
                  model_in_base={"matrix": transform.tolist()}, sigma=sigma,
                  landmark_fit={"mode": mode, "time": datetime.now().isoformat(), "residual_mm": errors,
                                "rpy_deg": Rotation.from_matrix(transform[:3, :3]).as_euler("xyz", degrees=True).tolist(),
                                "point_sigma_mm": args.point_sigma_mm, "max_residual_mm": args.max_residual_mm,
                                "records_sha256": hashlib.sha256(contents).hexdigest(),
                                "design_model_sha256": hashlib.sha256(design.read_bytes()).hexdigest(),
                                "robot_description_sha256": records["robot_description_sha256"]})
    if args.out.resolve() == placement.resolve():
        raise ValueError("Save the fit to a review file before applying it")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_yaml(args.out, result)
    print("Landmark residuals (mm): " + ", ".join(f"{name}={value:.2f}" for name, value in errors.items()))
    print(f"Fitted placement: {args.out}")
    return 0


def apply_placement(args, files, cfg):
    from construct_robot.core.hbeam_placement import move_hbeam_joint
    from scan_l0.hbeam_teach_placement import load_placement

    placement = load_placement(args.fit)["doc"]
    fit = placement["landmark_fit"]
    if fit["mode"] != "real" or placement["placeholder"]:
        raise ValueError("Only a fit from real landmark captures can be applied to the cell")
    for path, key in ((args.records, "records_sha256"), (files["design_model"], "design_model_sha256")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != fit[key]:
            raise ValueError(f"{path} changed after the fit. Calculate it again.")
    xml, robot = live_model(cfg, 8.0)
    if landmark_hardware_mode(robot) != "real" or hashlib.sha256(xml.encode()).hexdigest() != fit["robot_description_sha256"]:
        raise ValueError("The active real robot model differs from the landmark capture model")
    move_hbeam_joint(robot, placement)
    backup = args.fit.with_name(f"site_placement_before_{datetime.now():%Y%m%d_%H%M%S_%f}.yaml")
    write_file(backup, files["placement"].read_bytes())
    write_yaml(files["placement"], placement)
    print(f"Applied {files['placement']}. Restart the GUI to load the calibrated H-beam model.")
    return 0


def option_given(args, name):
    return any(arg == name or arg.startswith(name + "=") for arg in args)


def teach(args, cfg):
    from hongik_scan_ros import kiro_teach, lab_hbeam
    from hongik_scan_ros.hardware import classify_urdf

    xml, _ = live_model(cfg, 8.0)
    _, mode = classify_urdf(xml)
    if mode not in {"simulation", "real"}:
        raise ValueError(f"Cannot teach with active hardware mode {mode}")
    directory = Path(args.dir).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    saved = lab_hbeam.keep_previous_teach(directory)
    if saved is not None:
        print(f"Previous teaching saved in {saved}", flush=True)
    sensor_ip = args.sensor_ip or ("127.0.0.1" if mode == "simulation" else cfg["sensor"]["ip"])
    return kiro_teach.main([
        "--position", f"{lab_hbeam.JOINT_POSITION[args.joint]}G", "--prefix", str(directory),
        "--platform-config", args.platform_config, "--setup-file", args.setup,
        "--calib-file", args.calib_file, "--frames", str(args.frames),
        "--sensor-ip", sensor_ip, "--sensor-port", str(args.sensor_port),
    ])


def scan_platform_config(platform_file):
    """Use the H-beam constraints and the scene's wrist cable policy for scans."""
    platform = read_yaml(platform_file)
    params = platform["/**"]["ros__parameters"] if "/**" in platform else platform
    params["kiro"]["robot_constraints"] = str(SCAN_CONSTRAINTS)
    cable = params["kiro"].get("cable_collision")
    if cable and cable.get("link") == "hongik_torch_cable":
        cable["follow_moveit_for"] = [link for link in (cable.get("checked_against") or ())
                                     if link in {"right_manipulator_link4", "right_manipulator_link5"}]
    scan_file = platform_file.with_name(f"{platform_file.stem}.hbeam_scan{platform_file.suffix}")
    write_yaml(scan_file, platform)
    return scan_file


def scan_platform_with_wire(lab, platform_file, output, joint, wire_doc):
    """Keep the scan's wire and its source programme on the same TCP geometry."""
    from construct_robot.application.hbeam_weld_reference import source_record
    from hongik_scan_ros.kiro_inputs import platform_file as resolve_file
    from scan_core.wire_geometry import from_wire_record

    document = read_yaml(platform_file)
    params = document["/**"]["ros__parameters"] if "/**" in document else document
    programme = params["kiro"]["programme"]
    tcp_frame = params["kiro"]["tcp_frame"]
    output.mkdir(parents=True, exist_ok=True)
    wire_path = output / f"wire_tip_{hashlib.sha256(json.dumps(wire_doc, sort_keys=True).encode()).hexdigest()[:12]}.yaml"
    write_yaml(wire_path, wire_doc)
    geometry = from_wire_record(wire_doc, tcp_frame, path=wire_path)
    for key in ("file", "sensor_mount_record"):
        if programme.get(key):
            programme[key] = str(resolve_file(platform_file, programme[key]))
    for key in ("by_joint", "by_position"):
        if key in programme:
            programme[key] = {name: str(resolve_file(platform_file, value)) for name, value in programme[key].items()}
    source = Path(programme["by_joint"][joint])
    placed = lab.lab_programme(json.loads(source.read_text(encoding="utf-8")), geometry.tcp_from_wire_mm, tcp_frame,
                               wire_record=geometry.record(), src_ref=source_record(source))
    digest = hashlib.sha256(json.dumps(placed, sort_keys=True).encode()).hexdigest()[:12]
    programme_path = output / f"scan_programme_{digest}.json"
    write_file(programme_path, json.dumps(placed, indent=1).encode())
    programme["by_joint"][joint] = str(programme_path)
    programme["wire_tip_offset"] = str(wire_path)
    digest = hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()[:12]
    path = output / f"scan_platform_{digest}.yaml"
    write_yaml(path, document)
    return path


def scan_run_platform(lab, parsed, *, use_launch_stickout):
    from hongik_scan_ros.kiro_inputs import resolve_wire_record

    platform = scan_platform_config(Path(parsed.platform_config).expanduser().resolve())
    stickout = os.environ.get("CONSTRUCT_HBEAM_WIRE_STICKOUT_MM", "").strip()
    if not use_launch_stickout or not stickout:
        return platform
    record = resolve_wire_record(platform)
    if not record:
        raise ValueError("H형강 와이어 기준 파일을 확인하세요.")
    wire_doc = read_yaml(Path(record["path"]))
    length = float(stickout)
    if not math.isfinite(length) or length <= 0.:
        raise ValueError("H형강 런치의 와이어 돌출길이가 유효하지 않습니다.")
    if wire_doc["stickout_mm"] == length:
        return platform
    wire_doc["stickout_mm"] = length
    output = Path(parsed.out_root).expanduser().resolve() / "scan_config"
    selected = scan_platform_with_wire(lab, platform, output, parsed.joint, wire_doc)
    print(f"H형강 스캔 와이어 · 런치 설정 {length:g} mm · {selected}", flush=True)
    return selected


def scan_standoff_mm(cli_value, global_input, sensor_limits_mm):
    """Use an explicit distance or a distance saved for this joint's working folder."""
    value = cli_value
    if value is None:
        settings = Path(global_input).expanduser().with_name("scan_settings.yaml")
        if settings.is_file():
            data = read_yaml(settings) or {}
            if not isinstance(data, dict):
                raise ValueError(f"Invalid scan settings in {settings}")
            value = data.get("standoff_mm")
    if value is None:
        return None
    distance = float(value)
    near, far = sensor_limits_mm
    if not math.isfinite(distance) or not near <= distance <= far:
        raise ValueError(f"Scan standoff must be inside the sensor range {near:g}–{far:g} mm")
    return distance


def check_scan_server(platform_file, *, require_saved_teach=False, require_fixture_optics=False):
    from ament_index_python.packages import get_package_share_directory
    from construct_robot.application.hbeam_scan_fixture import OPTICAL_KEEPOUT_STATUS
    from construct_robot.application.hbeam_sense_poses import SCAN_TEACH_STATUS
    from hongik_scan_ros.kiro_inputs import resolve_robot_constraints
    import rclpy
    from std_srvs.srv import Trigger

    local_sha = hashlib.sha256(SCAN_CONSTRAINTS.read_bytes()).hexdigest()
    profile = resolve_robot_constraints(platform_file, share=get_package_share_directory)
    if profile["sha256"] != local_sha:
        raise ValueError("스캐너 위 · 토치 아래 제약을 불러오려면 H형강 센싱 서버를 다시 시작하세요.")

    rclpy.init()
    node = rclpy.create_node("hbeam_check_scan_constraints")
    try:
        client = node.create_client(Trigger, SCAN_STATUS)
        if not client.wait_for_service(timeout_sec=5.0):
            raise ValueError("H형강 센싱 서버에 연결되지 않아 스캔 자세 제약을 확인할 수 없습니다.")
        servers = node.count_publishers(SCAN_ACTION_STATUS)
        if servers > 1:
            raise ValueError(f"H형강 왕복 스캔 서버가 {servers}개 실행 중입니다. 이전 런치의 스캔 서버를 종료하세요.")
        if servers == 0:
            raise ValueError("H형강 왕복 스캔 액션 서버에 연결되지 않았습니다.")
        future = client.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(node, future, timeout_sec=5.0)
        reply = future.result() if future.done() else None
        if not reply or not reply.success or reply.message.partition(" ")[0] != f"constraint_profile_sha256={local_sha}":
            raise ValueError("스캐너 위 · 토치 아래 제약을 불러오려면 H형강 센싱 서버를 다시 시작하세요.")
        if require_saved_teach and SCAN_TEACH_STATUS not in reply.message.split():
            raise ValueError("3G 저장 교시를 적용하려면 H형강 센싱 서버를 다시 시작하세요.")
        if require_fixture_optics and OPTICAL_KEEPOUT_STATUS not in reply.message.split():
            raise ValueError("3G 스캔의 자석 작업영역 시야 계산을 적용하려면 H형강 센싱 서버를 다시 시작하세요.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


def check_scan_placement(data, *, placement_file=None, design_file=None, enforce=True):
    from construct_robot.core.hbeam_placement import JOINT_PLACEMENT_WARNING, joint_line_displacement, joint_line_warning

    fit = data.get("lab_teach_placement", {})
    if (fit.get("sigma_at") or {}).get("statement") == "joint":
        # Recompute from the source records so an existing placement with an
        # origin-based warning can run through the corrected check unchanged.
        from scan_l0 import hbeam_teach_placement as HP
        from scan_l0.kiro_joint_spec import load_design_model

        declared = fit["placement_declaration"]
        declaration = HP.load_placement(placement_file or declared["path"])
        design = fit["design_model"]
        model = load_design_model(design_file or design["path"])
        if (declaration["sha256"] != declared["sha256"] or model["sha256"] != design["sha256"]
                or declaration["sigma_at"] != "joint" or data["frame"] != declaration["doc"]["frame"]):
            raise ValueError("기준 배치 또는 설계 모델이 변경되었습니다. 교시의 배치 계산을 다시 실행하세요.")
        if body := declared.get("body_from"):
            declaration = HP.placement_from_body(declaration, body["path"])
            if declaration["body_from"]["sha256"] != body["sha256"]:
                raise ValueError("참조한 다른 조인트의 배치가 변경되었습니다. 배치 계산을 다시 실행하세요.")
        joint = HP.model_hit_line(model["doc"]["joints"][data["joint"]])
        check = joint_line_displacement(declaration, data["T_base_model"], joint)
        details = " / ".join(f"{end} {across:+.1f}, {normal:+.1f} mm"
                             for end, (across, normal) in zip(("S", "E"), check["ends_across_normal_mm"]))
        print(f"교시 용접선 배치 검사 · 횡방향/법선 {details} · 허용 {check['limit_mm']:.1f} mm", flush=True)
        warning = joint_line_warning(check)
    else:
        warning = next((w for w in fit.get("warnings", []) if w.startswith(JOINT_PLACEMENT_WARNING)
                        and " x the declared translation sigma (" in w), "")
    if warning and enforce:
        raise ValueError(f"교시 용접선이 H형강 기준 배치의 허용 오차를 벗어나 실기 수집을 중단합니다. {warning}")
    if warning:
        print(warning, flush=True)


def check_motion_inputs(command, args, files, cfg, *, robot_xml=None):
    from hongik_scan_ros.hardware import classify_urdf
    from hongik_scan_ros.lab_hbeam_arrive import newest_arrive, newest_run_result

    xml, robot = live_model(cfg, 8.0) if robot_xml is None else (robot_xml, checked_model(robot_xml))
    _, mode = classify_urdf(xml)
    if mode != args.expected_mode:
        raise ValueError(f"Active hardware mode is {mode}; the command expects {args.expected_mode}")
    if command == "run":
        data = json.loads(Path(args.global_input).expanduser().read_text())
    if command != "leave":
        placement_file = files["placement"]
        placement = read_yaml(placement_file)
        if args.expected_mode == "real" and not args.dry_run and placement.get("placeholder") is not False:
            raise ValueError("Set the measured H-beam placement and its uncertainty in placement.yaml before real motion")
        if placement.get("landmark_fit") and not placement["placeholder"]:
            import numpy as np
            from construct_robot.core.hbeam_placement import BASE_FRAME, MODEL_FRAME, fixed_transform

            root_from_base = fixed_transform(robot, "World", BASE_FRAME)
            root_from_model = fixed_transform(robot, "World", MODEL_FRAME)
            if not np.allclose(np.linalg.solve(root_from_base, root_from_model), placement["model_in_base"]["matrix"], atol=1e-8):
                raise ValueError("Restart the robot launch to load the calibrated H-beam placement")
            if command == "run":
                declared = data.get("lab_teach_placement", {}).get("placement_declaration", {})
                if declared.get("sha256") != hashlib.sha256(placement_file.read_bytes()).hexdigest():
                    raise ValueError("Recalculate the joint placement from the current landmark fit")
    if command == "run":
        from construct_robot.application.hbeam_sense_poses import scan_teaching_applies

        if args.expected_mode == "real":
            check_scan_placement(data, placement_file=placement_file, design_file=files["design_model"], enforce=not args.dry_run)
        check_scan_server(Path(args.platform_config), require_saved_teach=scan_teaching_applies(args),
                          require_fixture_optics=args.joint == "web")
        return robot, data
    if command == "arrive":
        result = newest_run_result(args.result)
    else:
        arrived = json.loads(newest_arrive(args.arrive).read_text(encoding="utf-8"))
        result = Path(arrived["result"]["path"])
    record = json.loads(result.read_text(encoding="utf-8"))
    model = Path(record["run_dir"]) / "robot/robot_description.urdf"
    if model.read_bytes() != xml.encode():
        raise ValueError("The scan used a different robot description. Use the model that recorded the scan.")


def run_checked_scan(lab_hbeam, parsed, args, files, cfg, active_reference, *, check_robot=None):
    """Validate the same live URDF/TF/ACM snapshot that is passed to the scan."""
    from construct_robot.application.hbeam_sense_poses import (
        scan_reference_override, scan_teaching_applies, scan_teaching_reference,
    )

    reference = Path(parsed.cell_reference).expanduser().resolve()
    describe = lab_hbeam.robot_description
    started = monotonic()

    def snapshot(*reader_args, **reader_kwargs):
        model = describe(*reader_args, **reader_kwargs)
        robot, placement = check_motion_inputs("run", parsed, files, cfg, robot_xml=model[0])
        if check_robot is not None:
            check_robot(robot)
        # The server reads the taught reference from its launch-declared path.
        if scan_teaching_applies(parsed):
            override = scan_teaching_reference(placement, robot, cfg["eoat_frame"])
        else:
            saved_1g = parsed.joint == "top_flange" and not parsed.view_of and parsed.completed_pass is None
            override = scan_reference_override(parsed.joint, reference, placement, use_saved_reference=saved_1g)
        if override is None:
            write_file(active_reference, reference.read_bytes())
        else:
            write_yaml(active_reference, override)
            print(f"스캔 기준 자세 · {override['source']} · J1–J6 {override['joints_deg']}°", flush=True)
        print(f"스캔 입력 검증 {monotonic() - started:.2f} s", flush=True)
        return model

    return lab_hbeam.main(["run", *args, "--cell-reference", str(active_reference)], scan_description=snapshot)


def estimate_with_weld_comparison(lab_hbeam, args):
    from hongik_scan_ros.lab_hbeam_arrive import newest_record

    result = newest_record(args.result, "LAB_HBEAM_RESULT.json",
                           lambda d: not d.get("dry_run") and (d.get("capture") or {}).get("status") == "OK",
                           "run with a finished capture")
    args.result = str(result)
    with (result.parent / ".estimate.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"An estimate is already running for {result.parent.name}") from None
        rc = lab_hbeam.cmd_estimate(args)
        if rc == 0:
            from construct_robot.nodes.hbeam_scan_result_viz import show_shared_result

            show_shared_result(result)
        record = json.loads(result.read_text())
        if rc or not WELD_REFERENCES.is_file() or record.get("joint") != "web" or record.get("p1_rescan"):
            return rc
        estimate_path = (record.get("end_estimate") or {}).get("path")
        if estimate_path and json.loads(Path(estimate_path).read_text()).get("stage") == "post_weld":
            return rc
        from construct_robot.application.hbeam_weld_reference import compare, scan_frame

        try:
            report = compare(read_yaml(WELD_REFERENCES), scan_frame(result.parent))
            path = result.parent / "ends/weld_reference_comparison.json"
            write_file(path, (json.dumps(report, indent=2) + "\n").encode())
            delta = report["anchor_E_shift_joint_mm"]
            print(f"3G 용접 기준과 비교 · E 이동 along {delta['along_s_to_e']:+.2f} / across {delta['across']:+.2f} / "
                  f"normal {delta['normal']:+.2f} mm · 회전 {report['rotation_deg']:.2f}° · 검토용 {path}", flush=True)
        except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
            print(f"WARNING: 3G 용접 기준 비교 · {error}", flush=True)
    return rc


def scan_weld_step(command, args, lab_hbeam, cfg, active_reference, source):
    from construct_robot.application import hbeam_scan_weld as weld
    from construct_robot.application.hbeam_sensing import HBeamFiles, TOUCH_LABELS

    parser = argparse.ArgumentParser(prog=f"hbeam {command}")
    parser.add_argument("--session", required=True, type=Path)
    parser.add_argument("--joint", choices=sorted(lab_hbeam.JOINT_POSITION), required=True)
    if command != "weld-reference":
        parser.add_argument("--pass-index", type=int, choices=(1, 2), required=True)
    if command in {"weld-reference", "weld-targets", "weld-estimate"}:
        parser.add_argument("--result", type=Path, required=True)
    if command == "weld-record":
        parser.add_argument("--label", choices=TOUCH_LABELS, required=True)
    parsed = parser.parse_args(args)
    files = HBeamFiles(parsed.session.expanduser().resolve(), parsed.joint)
    if command == "weld-reference":
        print(f"용접 전 기준 스캔 저장 · {weld.save_reference(files, parsed.result)}", flush=True)
        return 0
    number = parsed.pass_index
    if command == "weld-record":
        paths = weld.calibration_files(files, number)
        with active_reference.with_suffix(".lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return record_touch(SimpleNamespace(records=paths.records, label=parsed.label), cfg,
                                save_weld_touch=lambda *sample: weld.save_touch_sample(files, number, parsed.label, *sample))
    if command == "weld-fit":
        path, fit = weld.fit_pass(files, number)
        residual = max(fit["metrics"]["left_at_points_mm"])
        print(f"P{number} 용접자세 2점 보정 · 최대 잔차 {residual:.2f} mm · {path}", flush=True)
        return 0
    parsed.result, capture = weld._captured(files, parsed.result)
    if command == "weld-estimate" and number == 2:
        weld.prepare_p2_estimate(files, parsed.result)
        refresh_cap_surface(Path(os.environ["HONGIK_FS_PREFIX"]) / "kiro_adapter/endpoint_estimator")
    else:
        weld.check_scan_inputs(files, number)
    weld.invalidate_target(files, number)
    needs_ends = not (capture.get("end_estimate") or capture.get("touch_candidate"))
    if command == "weld-estimate" or needs_ends:
        estimate_args = lab_hbeam.build_parser().parse_args([
            "estimate", "--result", str(parsed.result), "--cell-reference", str(files.reference),
            "--r5-python", os.environ["R5_PYTHON"], "--r5-root", str(source),
        ])
        rc = estimate_with_weld_comparison(lab_hbeam, estimate_args)
        if rc:
            return rc
    path, targets = weld.write_targets(files, parsed.result, number)
    print(f"P{number} 스캔 용접 목표 저장 · 와이어 {1000 * targets['wire_tcp_m'][2]:g} mm · {path}", flush=True)
    return 0


def main(argv):
    prefix = Path(os.environ["HONGIK_FS_PREFIX"])
    source = Path(os.environ["HONGIK_FS_SOURCE_ROOT"])
    site = Path(os.environ.get("HONGIK_HBEAM_SITE", prefix / "kiro_site/site.yaml")).expanduser().resolve()
    os.environ["HONGIK_HBEAM_SITE"] = str(site)
    if not argv or argv[0] in ("--help", "-h"):
        print("hbeam prepare | start | server | record-landmark | fit-placement | apply-placement\n"
              "      teach | place | run | estimate | show | record-touch | touch | arrive | leave\n"
              "      weld-reference | weld-record | weld-fit | weld-targets | weld-estimate\n"
              "Use hbeam <step> --help. Run, arrive and leave plan by default. --execute enables supervised motion.")
        return 0
    command, *args = argv
    if command == "prepare":
        argparse.ArgumentParser(prog="hbeam prepare", description="Refresh site programmes for the local v5 model").parse_args(args)
        prepare_adapter(prefix, source)
        return prepare(site, source)
    if not site.is_file():
        raise ValueError(f"Site file {site} is missing. Run hbeam prepare first.")
    from hongik_scan_ros import lab_hbeam

    if command == "show":
        from construct_robot.nodes.hbeam_scan_result_viz import show_result

        parser = argparse.ArgumentParser(prog="hbeam show", description="Display a completed H-beam capture in RViz")
        parser.add_argument("--result", type=Path, required=True)
        return show_result(parser.parse_args(args).result.expanduser().resolve())

    files = lab_hbeam.site_files(site)
    cfg = lab_hbeam._params(files["platform_config"])
    acquisition = Path(os.environ.get("HONGIK_HBEAM_ACQUISITION", prefix / "sessions/acquisitions")).expanduser().resolve()
    active_reference = site.parent / f"cell_reference_domain_{os.environ['ROS_DOMAIN_ID']}.yaml"
    if command in SCAN_WELD_STEPS:
        return scan_weld_step(command, args, lab_hbeam, cfg, active_reference, source)
    if command in {"start", "server"}:
        parser = argparse.ArgumentParser(prog=f"hbeam {command}", description="Start the Hongik scan server")
        parser.add_argument("--mode", choices=("real", "simulation"), default="simulation")
        parser.add_argument("--sensor-ip", help="Laser IP, simulation defaults to loopback")
        parser.add_argument("--sensor-port", type=int, default=0)
        parser.add_argument("--mock-reference", type=Path, help="Start the mock arm at a taught cell_reference_posture.yaml")
        parser.add_argument("--rviz", action="store_true")
        start = parser.parse_args(args)
        if command == "server" and (start.mock_reference or start.rviz):
            raise ValueError("--mock-reference and --rviz require 'hbeam start'")
        if start.mock_reference and start.mode != "simulation":
            raise ValueError("--mock-reference requires simulation mode")
        mock_reference = str(start.mock_reference.expanduser().resolve(strict=True)) if start.mock_reference else ""
        acquisition.mkdir(parents=True, exist_ok=True)
        os.environ["R5_CELL_REFERENCE_POSTURE"] = str(active_reference)
        scan_platform = scan_platform_config(files["platform_config"])
        launch = ["ros2", "launch", str(PROJECT / "construct_robot/launch/hongik_hbeam.launch.py"),
                  f"start_moveit:={str(command == 'start').lower()}",
                  f"platform_config:={scan_platform}", f"calib_file:={files['calib_file']}",
                  f"expected_mode:={start.mode}", f"out_root:={acquisition}", f"use_rviz:={str(start.rviz).lower()}",
                  f"sensor_ip:={start.sensor_ip or ('127.0.0.1' if start.mode == 'simulation' else cfg['sensor']['ip'])}",
                  f"sensor_port:={start.sensor_port}"]
        if mock_reference:
            launch.append(f"mock_reference:={mock_reference}")
        if command == "start":
            launch.append(f"hbeam_placement:={files['placement']}")
        prepare_adapter(prefix, source)
        os.execvp("ros2", launch)
    if command not in UPSTREAM | PLACEMENT_STEPS | {"record-touch"}:
        raise ValueError(f"Unknown step: {command}. See hbeam --help.")
    if command not in PLACEMENT_STEPS | {"teach", "record-touch"} and ("--help" in args or "-h" in args):
        if command in MOVING:
            print("Planning is the default. Add --execute for supervised motion.\n", flush=True)
        return lab_hbeam.main([command, *args])
    if command == "place":
        parsed = lab_hbeam.build_parser().parse_args([command, *args])
        if parsed.joint == "top_flange":
            args.extend(("--model", str(top_flange_design(parsed.model, site.parent))))
        return lab_hbeam.main([command, *args])
    if command in {"run", "estimate"}:
        for key, value in (("--r5-python", os.environ["R5_PYTHON"]), ("--r5-root", str(source))):
            if not option_given(args, key):
                args.extend((key, value))
    if command == "estimate":
        return estimate_with_weld_comparison(lab_hbeam, lab_hbeam.build_parser().parse_args([command, *args]))
    if command == "run" and not option_given(args, "--acquisition-root"):
        args.extend(("--acquisition-root", str(acquisition)))
    if command in MOVING:
        execute = "--execute" in args
        args = [arg for arg in args if arg != "--execute"]
        if not option_given(args, "--expected-mode"):
            args.extend(("--expected-mode", "simulation"))
        if not execute and not option_given(args, "--dry-run"):
            args.append("--dry-run")
        parsed = lab_hbeam.build_parser().parse_args([command, *args])
        if parsed.confirm != "each" and not (command == "run" and parsed.capture_only and parsed.confirm == "once"):
            raise ValueError("H-beam motion uses --confirm each, or --confirm once for capture-only scans")
        if command == "run":
            if parsed.p1_baseline:
                args.extend(("--weld-references", str(WELD_REFERENCES)))
            distance = scan_standoff_mm(parsed.standoff_mm, parsed.global_input, cfg["sensor"]["z_valid_mm"])
            if parsed.standoff_mm is None and distance is not None:
                args.extend(("--standoff-mm", str(distance)))
    if command == "teach":
        parser = argparse.ArgumentParser(prog="hbeam teach", description="Record the joint's reference pose and end profiles")
        parser.add_argument("--joint", required=True, choices=sorted(lab_hbeam.JOINT_POSITION))
        parser.add_argument("--dir", required=True)
        parser.add_argument("--platform-config", default=str(files["platform_config"]))
        parser.add_argument("--setup", default=str(files["setup"]))
        parser.add_argument("--calib-file", default=files["calib_file"])
        parser.add_argument("--frames", type=int, default=20)
        parser.add_argument("--sensor-ip", help="Laser IP, simulation defaults to loopback")
        parser.add_argument("--sensor-port", type=int, default=0)
        parsed = parser.parse_args(args)
    if command in {"record-touch", "record-landmark"}:
        parser = argparse.ArgumentParser(prog=f"hbeam {command}", description="Save a manually touched point")
        parser.add_argument("--records", type=Path, required=True)
        parser.add_argument("--label", choices="ABCD" if command == "record-landmark" else None, required=True)
        if command == "record-landmark":
            parser.add_argument("--model-mm", nargs=3, type=float, required=True)
            parser.add_argument("--expected-mode", choices=("simulation", "real"), required=True)
        parsed = parser.parse_args(args)
    if command in {"fit-placement", "apply-placement"}:
        parser = argparse.ArgumentParser(prog=f"hbeam {command}")
        parser.add_argument("--records", type=Path, required=True)
        if command == "fit-placement":
            parser.add_argument("--out", type=Path, required=True)
            parser.add_argument("--point-sigma-mm", type=float, required=True)
            parser.add_argument("--max-residual-mm", type=float, required=True)
        else:
            parser.add_argument("--fit", type=Path, required=True)
        parsed = parser.parse_args(args)
    if command in MOVING | PLACEMENT_STEPS | {"teach", "record-touch"}:
        with active_reference.with_suffix(".lock").open("w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("Another H-beam operation is using this session") from None
            if command == "teach":
                if parsed.joint == "top_flange":
                    parsed.setup = str(top_flange_setup(parsed.setup, site.parent)[0])
                return teach(parsed, cfg)
            if command in {"record-touch", "record-landmark"}:
                return record_touch(parsed, cfg, landmark=command == "record-landmark")
            if command == "fit-placement":
                return fit_placement(parsed, files["placement"], files["design_model"])
            if command == "apply-placement":
                return apply_placement(parsed, files, cfg)
            if command == "run":
                use_launch_stickout = not option_given(args, "--platform-config")
                parsed.platform_config = str(scan_run_platform(lab_hbeam, parsed, use_launch_stickout=use_launch_stickout))
                args.extend(("--platform-config", parsed.platform_config))
                if parsed.joint == "top_flange":
                    setup, model = top_flange_setup(parsed.setup, site.parent)
                    args.extend(("--setup", str(setup)))
                    files["design_model"] = model
                return run_checked_scan(lab_hbeam, parsed, args, files, cfg, active_reference)
            check_motion_inputs(command, parsed, files, cfg)
            return lab_hbeam.main([command, *args])
    return lab_hbeam.main([command, *args])


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (ValueError, OSError, RuntimeError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        print(f"H-beam: {error}", file=sys.stderr)
        sys.exit(2)
